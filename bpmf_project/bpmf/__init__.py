"""Bayesian Probabilistic Matrix Factorization (Salakhutdinov & Mnih, ICML 2008) + biased extension."""
from .bpmf import bpmf_chain, fit_bpmf
from .bpmf_bias import bpmf_bias_chain, fit_bpmf_bias
from .core import Posterior
from .model import BPMFRecommender

__all__ = ["BPMFRecommender", "Posterior", "fit_bpmf", "fit_bpmf_bias", "bpmf_chain", "bpmf_bias_chain"]
__version__ = "2.0.0"
