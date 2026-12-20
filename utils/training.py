import math

import torch
from torch_geometric.loader import DataLoader

from gnns.model_selector import ModelSelector
from utils.dataset_util.dataset_loaders import DatasetLoader
from utils.predictor_metrics import classification_metrics


class GNNTrainer:
    def __init__(
        self,
        dataset_name,
        model_name,
        lr=0.001,
        epochs=3000,
        clip_max=2.0,
        batch_size=64,
        early_stopping=1000,
        seed=42,
        eval_enabled=True,
    ):
        self.dataset_name = dataset_name
        self.model_name = model_name
        self.lr = lr
        self.epochs = epochs
        self.clip_max = clip_max

        self.batch_size = batch_size
        if self.dataset_name.startswith("syn"):
            self.batch_size = 64
        if self.model_name == "GAT":
            self.batch_size = 1
        if model_name == "RegGCN":
            self.batch_size = 1

        self.early_stopping = early_stopping
        self.seed = seed
        self.eval_enabled = eval_enabled
        self.logging = True
        if model_name == "RegGCN":
            self.input_type = "dense"
        else:
            if dataset_name in ["ba2-2motifs"]:
                self.input_type = "dense"
            else:
                self.input_type = "sparse"

        if dataset_name in [
            "bareg1",
            "bareg2",
            "bareg3",
            "crippen",
            "triangles",
            "triangles_small",
        ]:
            self.type = "reg"
        else:
            self.type = "cls"

        if dataset_name in [
            "syn1",
            "syn2",
            "syn3",
            "syn4",
        ]:
            self.task = "node"
        else:
            self.task = "graph"

        self.dataset_loader = DatasetLoader(self.dataset_name, self.input_type, self.type)
        self.dataset_loader.task = self.task
        self.dataset_loader.load_dataset()
        self.dataset_loader.create_data_list()

        self.model_manager = ModelSelector(model_name, dataset_name)
        self.model_manager.model.type = self.type

        if self.dataset_name == "mutag":
            # self.model_manager.model.learning_rate = 0.001
            pass
        pass

    def evaluate_rmse(self, out, labels):
        """
        Calculates the accuracy between the prediction and the ground truth.
        :param out: predicted outputs of the explainer
        :param labels: ground truth of the data
        :returns: int accuracy
        """
        # preds = out.argmax(dim=1)
        # correct = preds == labels
        # acc = int(correct.sum()) / int(correct.size(0))
        # print(out)
        # print(labels)
        # print(out.shape, labels.shape)
        rmse = torch.nn.MSELoss(out, labels)
        rmse /= int(out.size(0))
        return rmse

    def evaluate_acc(self, out, labels):
        """
        Calculates the accuracy between the prediction and the ground truth.
        :param out: predicted outputs of the explainer
        :param labels: ground truth of the data
        :returns: int accuracy
        """
        preds = out.argmax(dim=1)
        labels = labels.argmax(dim=1)
        correct = preds == labels
        acc = int(correct.sum()) / int(correct.size(0))
        return acc

    def train(self):
        if self.task == "node":
            return self.train_node()
        elif self.task == "graph":
            if self.type == "reg":
                return self.train_graph_reg()
            elif self.type == "cls":
                return self.train_graph_cls()
            else:
                assert 0

    def train_node(self):
        """
        Train a explainer to explain node classifications
        :param _dataset: the dataset we wish to use for training
        :param _paper: the paper we whish to follow, chose from "GNN" or "PG"
        :param args: a dict containing the relevant model arguements
        """
        model = self.model_manager.model
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        criterion = torch.nn.CrossEntropyLoss()

        best_val_acc = -1.0
        best_val_loss = 99999999
        best_epoch = -1

        clip_max = 2.0

        for epoch in range(0, self.epochs):
            model.train()
            optimizer.zero_grad()
            out = model(
                self.dataset_loader.train_data_list.x,
                self.dataset_loader.train_data_list.edge_index,
            )
            loss = criterion(
                out[self.dataset_loader.train_mask],
                self.dataset_loader.train_data_list.y[self.dataset_loader.train_mask],
            )
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max)
            optimizer.step()

            if self.eval_enabled:
                model.eval()

            with torch.no_grad():
                out = model(
                    self.dataset_loader.train_data_list.x,
                    self.dataset_loader.train_data_list.edge_index,
                )

            # Evaluate train
            train_acc = self.evaluate_acc(
                out[self.dataset_loader.train_mask],
                self.dataset_loader.train_data_list.y[self.dataset_loader.train_mask],
            )
            test_acc = self.evaluate_acc(
                out[self.dataset_loader.test_mask],
                self.dataset_loader.train_data_list.y[self.dataset_loader.test_mask],
            )
            val_acc = self.evaluate_acc(
                out[self.dataset_loader.val_mask],
                self.dataset_loader.train_data_list.y[self.dataset_loader.val_mask],
            )

            print(
                f"Epoch: {epoch}, train_acc: {train_acc:.4f}, val_acc: {val_acc:.4f}, train_loss: {loss:.4f}"
            )

            if val_acc > best_val_acc:  # New best results
                print("Val improved")
                best_val_acc = val_acc
                best_epoch = epoch
                # store_checkpoint(_paper, _dataset, model, train_acc, val_acc, test_acc, best_epoch)
                self.model_manager.store_checkpoint(
                    self.model_name, self.dataset_name, model, train_acc, val_acc, best_epoch
                )

            if epoch - best_epoch > self.early_stopping and best_val_acc > 0.99:
                break

        self.model_manager.load_best_model(best_epoch, self.eval_enabled)
        model = self.model_manager.model

        out = model(
            self.dataset_loader.train_data_list.x, self.dataset_loader.train_data_list.edge_index
        )

        # Train eval
        train_acc = self.evaluate_acc(
            out[self.dataset_loader.train_mask],
            self.dataset_loader.train_data_list.y[self.dataset_loader.train_mask],
        )
        test_acc = self.evaluate_acc(
            out[self.dataset_loader.test_mask],
            self.dataset_loader.train_data_list.y[self.dataset_loader.test_mask],
        )
        val_acc = self.evaluate_acc(
            out[self.dataset_loader.val_mask],
            self.dataset_loader.train_data_list.y[self.dataset_loader.val_mask],
        )

        print(f"final train_acc:{train_acc}, val_acc: {val_acc}, test_acc: {test_acc}")

        if model.type == "cls":
            self.model_manager.store_best_checkpoint(
                self.model_name, self.dataset_name, model, train_acc, val_acc, best_epoch
            )

        return

    def train_graph_cls(self):
        model = self.model_manager.model
        train_loader = DataLoader(
            self.dataset_loader.train_data_list, batch_size=self.batch_size, shuffle=True
        )
        val_loader = DataLoader(self.dataset_loader.val_data_list, batch_size=self.batch_size)
        test_loader = DataLoader(self.dataset_loader.test_data_list, batch_size=self.batch_size)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        best_val_acc = -1.0
        best_epoch = 0
        for epoch in range(self.epochs):
            model.train()
            for batch in train_loader:
                optimizer.zero_grad()
                logits = model(batch.x, batch.edge_index, batch.batch)
                loss = torch.nn.functional.cross_entropy(logits, batch.y.reshape(-1).long())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip_max)
                optimizer.step()

            model.eval()
            train_loss, train_acc = classification_metrics(model, train_loader)
            _, val_acc = classification_metrics(model, val_loader)
            print(
                f"Epoch {epoch}  train_acc {train_acc:.4f}  val_acc {val_acc:.4f}  train_loss {train_loss:.4f}"
            )
            if val_acc > best_val_acc:
                best_val_acc, best_epoch = val_acc, epoch
                self.model_manager.store_checkpoint(
                    self.model_name, self.dataset_name, model, train_acc, val_acc, best_epoch
                )
            if epoch - best_epoch > self.early_stopping:
                break

        self.model_manager.load_best_model(best_epoch, self.eval_enabled)
        model.eval()
        _, train_acc = classification_metrics(model, train_loader)
        _, test_acc = classification_metrics(model, test_loader)
        _, val_acc = classification_metrics(model, val_loader)
        print(f"Final train_acc {train_acc:.4f}  val_acc {val_acc:.4f}  test_acc {test_acc:.4f}")
        self.model_manager.store_best_checkpoint(
            self.model_name, self.dataset_name, model, train_acc, val_acc, best_epoch
        )
        self.model_manager.store_checkpoint(
            self.model_name, self.dataset_name, model, train_acc, val_acc, -2
        )

    def train_graph_reg(self):
        model = self.model_manager.model

        train_loader = DataLoader(
            self.dataset_loader.train_data_list, batch_size=self.batch_size, shuffle=True
        )
        val_loader = DataLoader(
            self.dataset_loader.val_data_list, batch_size=self.batch_size, shuffle=False
        )
        # test_loader = DataLoader(self.dataset_loader.test_data_list, batch_size=self.batch_size, shuffle=False)

        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        best_val_rmse = 99999999
        best_val_mape = 99999999
        best_val_loss = 99999999
        best_epoch = 0

        for epoch in range(0, self.epochs):
            model.train()

            # Use pytorch-geometric batching method
            for data in train_loader:
                optimizer.zero_grad()
                out = model(data.x, data.edge_index, data.batch, data.edge_mask)
                loss = model.loss(out, data.y).sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip_max)
                optimizer.step()

            model.eval()
            # Evaluate train

            if self.type == "reg":
                with torch.no_grad():
                    # there are three loss: cross entropy for cls, mse and mape for reg
                    train_mse = 0
                    train_mape = 0
                    count = 0
                    for data in train_loader:
                        out = model(data.x, data.edge_index, data.batch, data.edge_mask)
                        train_mse += model.mse_loss(out, data.y)
                        train_mape += model.mape(out, data.y).sum()
                        count += len(data.y)
                        # assert 0

                    train_rmse = math.sqrt(float(train_mse) / int(count))
                    train_mape = float(train_mape) / int(count)

                    def do_val_alt(the_loader):
                        the_mse, the_mape = 0.0, 0.0
                        count = 0
                        for data in the_loader:
                            out = model(data.x, data.edge_index, data.batch, data.edge_mask)
                            the_mse += model.mse_loss(out, data.y)
                            the_mape += model.mape(out, data.y).sum()
                            count += len(data.y)
                        # print('val mape: ', val_mape, len(val_set_alt))
                        the_rmse = math.sqrt(the_mse / count)
                        the_mape = float(the_mape) / count
                        return the_rmse, the_mape

                    val_rmse, val_mape = do_val_alt(val_loader)

                if val_mape < best_val_mape:  # New best results
                    if self.logging:
                        print("Val improved")
                        print(
                            f"Epoch: {epoch}, train_rmse: {train_rmse:.6f}, train_mape: {train_mape: .6f}, "
                            f"val_rmse: {val_rmse:.6f}, val_mape: {val_mape: .6f}"
                        )

                    best_val_rmse = val_rmse
                    best_val_mape = val_mape
                    best_epoch = epoch
                    self.model_manager.store_checkpoint(
                        self.model_name, self.dataset_name, model, train_mape, val_mape, best_epoch
                    )

                # Early stopping
                if epoch - best_epoch > self.early_stopping:
                    break

        self.model_manager.load_best_model(best_epoch, self.eval_enabled)
        model = self.model_manager.model
        self.model_manager.store_best_checkpoint(
            self.model_name, self.dataset_name, model, train_mape, val_mape, best_epoch
        )
        self.model_manager.store_checkpoint(
            self.model_name, self.dataset_name, model, train_mape, val_mape, -2
        )
