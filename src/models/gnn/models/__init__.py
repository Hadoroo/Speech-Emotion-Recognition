"""Graph classification models."""

from importlib import import_module

FiveLayerGCN = import_module(".5_layers_gcn_model", __package__).FiveLayerGCN
FiveLayerGAT = import_module(".5_layers_gat_model", __package__).FiveLayerGAT
FiveLayerGraphSAGE = import_module(".5_layers_graphsage_model", __package__).FiveLayerGraphSAGE

__all__ = ["FiveLayerGCN", "FiveLayerGAT", "FiveLayerGraphSAGE"]
