import torch
from torch.utils.data import DataLoader
from typing import Union, List, Optional, Dict, Any
import os
import re
from nonlinear_solver import NonlinearSolver
import gc
import scipy


class SupervisedTrainer:
    def __init__(
        self,
        solver: NonlinearSolver,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        val_cadence: int = 10,
        optimizers: Union[torch.optim.Optimizer, List[torch.optim.Optimizer]] = None,
        schedulers: Union[
            torch.optim.lr_scheduler._LRScheduler,
            List[torch.optim.lr_scheduler._LRScheduler],
        ] = None,
        cache_clear_cadence: int = 10,
        checkpoint_dir: str = "checkpoints",
        start_using_init_epoch: int = -1,
        use_nearest_neighbors=False,
    ):
        self.solver = solver
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizers = (
            optimizers
            if isinstance(optimizers, list)
            else [optimizers] if optimizers else []
        )
        self.schedulers = (
            schedulers
            if isinstance(schedulers, list)
            else [schedulers] if schedulers else []
        )
        self.val_cadence = val_cadence
        self.cache_clear_cadence = cache_clear_cadence
        self.checkpoint_dir = checkpoint_dir

        self.train_mse_loss_record = []
        self.train_avg_itrs_record = []
        self.val_mse_loss_record = []
        self.val_avg_itrs_record = []

        self.last_val_mse_loss = None
        self.last_val_avg_itrs = None

        self.current_epoch = 0

        self.accumulate_gradients = False
        self.start_using_init_epoch = start_using_init_epoch
        self.use_nearest_neighbors = use_nearest_neighbors

        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def get_parameters_initial_training(self):
        parameters_initial = (
            torch.stack(self.psi_hat_tracker[-50:]).median(dim=0).values
        )
        return parameters_initial

    def get_parameters_initial_interpolation(self, input_params):
        if self.use_nearest_neighbors:
            return self.get_parameters_initial_nearest_neighbor(input_params)

        training_parameters = self.train_loader.dataset.parameters

        parameters_initial_training = self.get_parameters_initial_training()

        parameters_initial_interpolation = torch.stack(
            [
                torch.tensor(
                    scipy.interpolate.griddata(
                        training_parameters.cpu().numpy(),
                        parameters_initial_training.cpu().numpy()[:, i],
                        input_params.cpu().numpy(),
                    )
                ).squeeze()
                for i in range(parameters_initial_training.shape[1])
            ]
        )
        # unsqueeze a dummy batch dimension if needed
        if len(parameters_initial_interpolation.shape) == 1:
            parameters_initial_interpolation = (
                parameters_initial_interpolation.unsqueeze(-1)
            )
        parameters_initial_interpolation = parameters_initial_interpolation.T

        return parameters_initial_interpolation

    def get_parameters_initial_nearest_neighbor(self, input_params):
        training_parameters = self.train_loader.dataset.parameters

        parameters_initial_training = self.get_parameters_initial_training()

        nearest_neighbors = torch.tensor(
            [
                (input_params[i] - training_parameters).square().sum(dim=1).argmin()
                for i in range(len(input_params))
            ]
        )

        return parameters_initial_training[nearest_neighbors]

    def get_parameters_initial_validation(self):
        return self.get_parameters_initial_interpolation(
            self.val_loader.dataset.parameters
        )

    def train_epoch(self):
        self.solver.train()
        epoch_mse_loss = 0.0
        avg_itrs = 0.0

        psi_hats_returned_this_epoch = torch.zeros(
            len(self.train_loader.dataset),
            self.solver.actual_Npou * self.solver.num_fields,
        )

        for optimizer in self.optimizers:
            optimizer.zero_grad()

        for (
            comparison_solns,
            input_params,
            dir_bcs,
            neu_bcs,
            indices,
        ) in self.train_loader:
            if not self.accumulate_gradients:
                for optimizer in self.optimizers:
                    optimizer.zero_grad()

            if (
                hasattr(self, "psi_hat_tracker")
                and self.current_epoch > self.start_using_init_epoch
                and self.start_using_init_epoch > -1
            ):
                parameters_initial = self.get_parameters_initial_training()[indices]
            else:
                parameters_initial = None

            loss, mse_loss, nodal_solns, psi_hat_returned, W, itrs, lambdas, F_eval = (
                self.solver.solve_multifield(
                    input_params,
                    comparison_solns,
                    dir_bcs=dir_bcs,
                    neu_bcs=neu_bcs,
                    parameters_initial=parameters_initial,
                )
            )

            loss.backward()
            if not self.accumulate_gradients:
                for optimizer in self.optimizers:
                    optimizer.step()

            epoch_mse_loss += mse_loss.item()
            avg_itrs += itrs

            psi_hats_returned_this_epoch[indices] = psi_hat_returned.detach().cpu()

        if self.accumulate_gradients:
            for optimizer in self.optimizers:
                optimizer.step()

        if not hasattr(self, "psi_hat_tracker"):
            self.psi_hat_tracker = []
        self.psi_hat_tracker.append(psi_hats_returned_this_epoch)

        epoch_mse_loss /= len(self.train_loader)
        avg_itrs /= len(self.train_loader)

        self.train_mse_loss_record.append(epoch_mse_loss)
        self.train_avg_itrs_record.append(avg_itrs)

        for scheduler in self.schedulers:
            scheduler.step()

        return epoch_mse_loss, avg_itrs

    def validate(self):
        if not self.val_loader:
            return None, None

        val_mse_loss = 0.0
        val_avg_itrs = 0.0

        if (
            hasattr(self, "psi_hat_tracker")
            and self.current_epoch > self.start_using_init_epoch
            and self.start_using_init_epoch > -1
        ):
            parameters_initial = self.get_parameters_initial_validation()
            if len(parameters_initial.shape) == 1:
                parameters_initial = parameters_initial.unsqueeze(0)
        else:
            parameters_initial = None

        with torch.no_grad():
            for (
                comparison_solns,
                input_params,
                dir_bcs,
                neu_bcs,
                indices,
            ) in self.val_loader:
                loss, mse_loss, nodal_solns, psi_hat, W, itrs, lambdas, F_eval = (
                    self.solver.solve_multifield(
                        input_params,
                        comparison_solns,
                        dir_bcs=dir_bcs,
                        neu_bcs=neu_bcs,
                        parameters_initial=(
                            parameters_initial[indices]
                            if parameters_initial is not None
                            else None
                        ),
                    )
                )

                val_mse_loss += mse_loss.item()
                val_avg_itrs += itrs

        val_mse_loss /= len(self.val_loader)
        val_avg_itrs /= len(self.val_loader)

        self.last_val_mse_loss = val_mse_loss
        self.last_val_avg_itrs = val_avg_itrs

        return val_mse_loss, val_avg_itrs

    def train(
        self,
        n_epochs: int,
        checkpoint_filename: Optional[str] = None,
        checkpoint_cadence: int = 10,
    ):
        end_epoch = self.current_epoch + n_epochs

        for epoch in range(self.current_epoch, end_epoch):
            train_mse_loss, train_avg_itrs = self.train_epoch()

            print(
                f"Epoch {epoch + 1}: Train MSE Loss: {train_mse_loss:.7e}, Train Avg Iters: {train_avg_itrs:.2f}"
            )

            # Perform validation on the first epoch (if it hasn't been done before) and then according to val_cadence
            if self.val_loader and (
                self.last_val_mse_loss is None or (epoch + 1) % self.val_cadence == 0
            ):
                val_mse_loss, val_avg_itrs = self.validate()
                print(
                    f"Validation MSE Loss: {val_mse_loss:.7e}, Validation Avg Iters: {val_avg_itrs:.2f}"
                )
                self.last_val_mse_loss = val_mse_loss
                self.last_val_avg_itrs = val_avg_itrs
            else:
                val_mse_loss, val_avg_itrs = (
                    self.last_val_mse_loss,
                    self.last_val_avg_itrs,
                )

            self.val_mse_loss_record.append(val_mse_loss)
            self.val_avg_itrs_record.append(val_avg_itrs)

            if (epoch + 1) % self.cache_clear_cadence == 0:
                torch.cuda.empty_cache()
                gc.collect()

            # Save checkpoint if filename is provided and we're at the right cadence
            if checkpoint_filename and ((epoch + 1) % checkpoint_cadence == 0):
                # self.save_checkpoint(f"{checkpoint_filename}_epoch_{epoch + 1}.pt")
                self.save_checkpoint(f"{checkpoint_filename}.pt")

            self.current_epoch = epoch + 1

        self.solver.eval()

    def dataset_sweep(
        self, dataset, batch_size: int = 16, run_in_eval_mode=True
    ) -> Dict[str, Any]:
        if run_in_eval_mode:
            self.solver.eval()
        else:
            self.solver.train()

        if dataset == self.train_loader.dataset:
            dataloader = self.train_loader
        elif dataset == self.val_loader.dataset:
            dataloader = self.val_loader
        else:
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        # turn off shuffle
        dataloader = torch.utils.data.DataLoader(
            dataloader.dataset, batch_size=batch_size, shuffle=False
        )

        all_outputs = {
            "loss": [],
            "mse_loss": [],
            "nodal_solns": [],
            "psi_hat": [],
            "W": [],
            "itrs": [],
            "lambdas": [],
            "F_eval": [],
        }

        with torch.no_grad():
            for comparison_solns, input_params, dir_bcs, neu_bcs, indices in dataloader:
                torch.cuda.empty_cache()
                gc.collect()
                if (
                    hasattr(self, "psi_hat_tracker")
                    and self.current_epoch > self.start_using_init_epoch
                    and self.start_using_init_epoch > -1
                ):
                    parameters_initial = self.get_parameters_initial_interpolation(
                        input_params
                    )
                    if len(parameters_initial.shape) == 1:
                        parameters_initial = parameters_initial.unsqueeze(0)
                else:
                    parameters_initial = None

                outputs = self.solver.solve_multifield(
                    input_params,
                    comparison_solns,
                    dir_bcs=dir_bcs,
                    neu_bcs=neu_bcs,
                    parameters_initial=parameters_initial,
                )
                for i, key in enumerate(all_outputs.keys()):
                    all_outputs[key].append(outputs[i])

        # Process and combine the collected outputs
        for key in all_outputs.keys():
            if isinstance(all_outputs[key][0], torch.Tensor):
                if all_outputs[key][0].dim() == 0:  # Handle 0-dimensional tensors
                    all_outputs[key] = torch.tensor(all_outputs[key]).cpu()
                else:
                    all_outputs[key] = torch.cat(all_outputs[key], dim=0).cpu()
            elif isinstance(all_outputs[key][0], (int, float)):
                all_outputs[key] = torch.tensor(all_outputs[key]).cpu()
            else:
                # For any other data types, keep as a list
                pass

        return all_outputs

    def train_dataset_sweep(self, batch_size: int = 16) -> Dict[str, Any]:
        return self.dataset_sweep(self.train_loader.dataset, batch_size)

    def val_dataset_sweep(self, batch_size: int = 16) -> Dict[str, Any]:
        if self.val_loader is None:
            raise ValueError("Validation loader is not set.")
        return self.dataset_sweep(self.val_loader.dataset, batch_size)

    def save_checkpoint(self, filename: str):
        checkpoint = {
            "epoch": self.current_epoch,
            "solver_state_dict": self.solver.state_dict(),
            "optimizer_state_dicts": [opt.state_dict() for opt in self.optimizers],
            "scheduler_state_dicts": [sched.state_dict() for sched in self.schedulers],
            "train_mse_loss_record": self.train_mse_loss_record,
            "train_avg_itrs_record": self.train_avg_itrs_record,
            "val_mse_loss_record": self.val_mse_loss_record,
            "val_avg_itrs_record": self.val_avg_itrs_record,
            "psi_hat_tracker": self.psi_hat_tracker,
        }
        torch.save(checkpoint, os.path.join(self.checkpoint_dir, filename))
        print(f"Checkpoint saved: {filename}")

    def load_checkpoint(self, filename: str, find_latest: bool = True):
        if find_latest:
            filename = self._find_latest_checkpoint(filename)
            if filename is None:
                print("No checkpoint found.")
                return

        checkpoint_path = os.path.join(self.checkpoint_dir, filename)
        if not os.path.exists(checkpoint_path):
            print(f"Checkpoint file not found: {checkpoint_path}")
            return

        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        self.current_epoch = checkpoint["epoch"]
        self.solver.load_state_dict(checkpoint["solver_state_dict"])

        for optimizer, state_dict in zip(
            self.optimizers, checkpoint["optimizer_state_dicts"]
        ):
            optimizer.load_state_dict(state_dict)

        for scheduler, state_dict in zip(
            self.schedulers, checkpoint["scheduler_state_dicts"]
        ):
            scheduler.load_state_dict(state_dict)

        self.train_mse_loss_record = checkpoint["train_mse_loss_record"]
        self.train_avg_itrs_record = checkpoint["train_avg_itrs_record"]
        self.val_mse_loss_record = checkpoint["val_mse_loss_record"]
        self.val_avg_itrs_record = checkpoint["val_avg_itrs_record"]

        if "psi_hat_tracker" in checkpoint:
            self.psi_hat_tracker = checkpoint["psi_hat_tracker"]

        print(f"Checkpoint loaded: {filename}")

    def _find_latest_checkpoint(self, base_filename: str) -> Optional[str]:
        pattern = re.compile(rf"{re.escape(base_filename)}_epoch_(\d+)\.pt")
        latest_epoch = -1
        latest_file = None

        for filename in os.listdir(self.checkpoint_dir):
            match = pattern.match(filename)
            if match:
                epoch = int(match.group(1))
                if epoch > latest_epoch:
                    latest_epoch = epoch
                    latest_file = filename

        return latest_file

    def state_dict(self):
        return {
            "current_epoch": self.current_epoch,
            "solver_state_dict": self.solver.state_dict(),
            "optimizer_state_dicts": [opt.state_dict() for opt in self.optimizers],
            "scheduler_state_dicts": [sched.state_dict() for sched in self.schedulers],
            "train_mse_loss_record": self.train_mse_loss_record,
            "train_avg_itrs_record": self.train_avg_itrs_record,
            "val_mse_loss_record": self.val_mse_loss_record,
            "val_avg_itrs_record": self.val_avg_itrs_record,
            "psi_hat_tracker": self.psi_hat_tracker,
        }

    def load_state_dict(self, state_dict):
        self.current_epoch = state_dict["current_epoch"]
        self.solver.load_state_dict(state_dict["solver_state_dict"])
        for optimizer, state_dict in zip(
            self.optimizers, state_dict["optimizer_state_dicts"]
        ):
            optimizer.load_state_dict(state_dict)
        for scheduler, state_dict in zip(
            self.schedulers, state_dict["scheduler_state_dicts"]
        ):
            scheduler.load_state_dict(state_dict)
        self.train_mse_loss_record = state_dict["train_mse_loss_record"]
        self.train_avg_itrs_record = state_dict["train_avg_itrs_record"]
        self.val_mse_loss_record = state_dict["val_mse_loss_record"]
        self.val_avg_itrs_record = state_dict["val_avg_itrs_record"]
        self.psi_hat_tracker = state_dict["psi_hat_tracker"]
