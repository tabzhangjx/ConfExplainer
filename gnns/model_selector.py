from gnns.DenseRegGCN_reg import RegGCN as RegDenseGCN
from gnns.GAT_reg import GAT
from gnns.GraphGCN_classify import GraphGCN as GraphGCN_cls
from gnns.GraphGCN_reg import RegGraphGCN
from gnns.NodeGCN_classify import NodeGCN as NodeGCN_cls
from utils.checkpoints import Checkpoints


def string_to_model(paper, dataset):
    """Compatibility with older scripts that use GNN and REG aliases."""
    return ModelSelector({"GNN": "GraphGCN", "REG": "RegGCN"}.get(paper, paper), dataset).model


def model_selector_(paper, dataset, device, pretrained=True, return_checkpoint=False):
    name = {"GNN": "GraphGCN", "REG": "RegGCN"}.get(paper, paper)
    manager = ModelSelector(name, dataset)
    checkpoint = manager.load_best_model(-1, True) if pretrained else None
    model = manager.model.to(device)
    return (model, checkpoint) if return_checkpoint else model


class ModelSelector(Checkpoints):
    def __init__(self, model_name, dataset_name, load_pretrain=False):
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.load_pretrain = load_pretrain
        self.model = self.select_gnn_model()
        if load_pretrain:
            self.load_best_model(-1, True)
        pass

    def select_gnn_model(self):
        if self.model_name == "GraphGCN":
            if self.dataset_name == "bareg1":
                return RegGraphGCN("train", 10, 200)
            elif self.dataset_name == "bareg2":
                return RegGraphGCN("train", 10, 21)
            elif self.dataset_name == "bareg3":
                return RegGraphGCN("train", 10, 20)
            elif self.dataset_name == "crippen":
                return RegGraphGCN("train", 14, 100)
            elif self.dataset_name == "benzene":
                return GraphGCN_cls("train", 14, 2)
            elif self.dataset_name == "flca":
                return GraphGCN_cls("train", 14, 2)
            elif self.dataset_name == "alca":
                return GraphGCN_cls("train", 14, 2)
            elif self.dataset_name == "mutag":
                return GraphGCN_cls("train", 14, 2)
            elif self.dataset_name in ["triangles", "triangles_small"]:
                return RegGraphGCN("train", 10, 100)
            elif self.dataset_name in ["ba2motif", "ba2-2motifs"]:
                return GraphGCN_cls("train", 10, 2)
            elif self.dataset_name in ["syn1"]:
                return GraphGCN_cls("train", 10, 4)
            elif self.dataset_name in ["syn2"]:
                return GraphGCN_cls("train", 10, 8)
            elif self.dataset_name in ["syn3"]:
                return GraphGCN_cls("train", 10, 2)
            elif self.dataset_name in ["syn4"]:
                return GraphGCN_cls("train", 10, 2)
        elif self.model_name == "NodeGCN":
            if self.dataset_name in ["syn1"]:
                return NodeGCN_cls("train", 10, 4)
            elif self.dataset_name in ["syn2"]:
                return NodeGCN_cls("train", 10, 8)
            elif self.dataset_name in ["syn3"]:
                return NodeGCN_cls("train", 10, 2)
            elif self.dataset_name in ["syn4"]:
                return NodeGCN_cls("train", 10, 2)
        elif self.model_name == "GAT":
            if self.dataset_name == "bareg1":
                return GAT("train", 10, 25)
            elif self.dataset_name == "bareg2":
                return GAT("train", 10, 120)
            elif self.dataset_name == "bareg3":
                return GAT("train", 10, 180)
            elif self.dataset_name == "crippen":
                return GAT("train", 14, 120)
            elif self.dataset_name in ["triangles", "triangles_small"]:
                return GAT("train", 10, 30)
        elif self.model_name == "RegGCN":
            if self.dataset_name == "bareg1":
                return RegDenseGCN("train", 25, 10, 20, 200, 0.2)
            elif self.dataset_name == "bareg2":
                return RegDenseGCN("train", 120, 10, 20, 21, 0.2)
            elif self.dataset_name == "bareg3":
                return RegDenseGCN("train", 120, 10, 20, 21, 0.2)
        raise ValueError(f"Unsupported model/dataset: {self.model_name}/{self.dataset_name}")
