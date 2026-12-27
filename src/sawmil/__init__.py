__version__ = "0.2.3"

from .bag import Bag as Bag
from .bag import BagDataset as BagDataset
from .bag_kernels import WeightedMeanBagKernel as WeightedMeanBagKernel
from .bag_kernels import make_bag_kernel as make_bag_kernel
from .kernels import RBF as RBF
from .kernels import BaseKernel as BaseKernel
from .kernels import Linear as Linear
from .kernels import Normalize as Normalize
from .kernels import Polynomial as Polynomial
from .kernels import Product as Product
from .kernels import Scale as Scale
from .kernels import Sigmoid as Sigmoid
from .kernels import Sum as Sum
from .nsk import NSK as NSK
from .sawmil import sAwMIL as sAwMIL
from .smil import sMIL as sMIL
from .svm import SVM as SVM

__all__ = [
    "NSK",
    "RBF",
    "SVM",
    "Bag",
    "BagDataset",
    "BaseKernel",
    "Linear",
    "Normalize",
    "Polynomial",
    "Product",
    "Scale",
    "Sigmoid",
    "Sum",
    "WeightedMeanBagKernel",
    "make_bag_kernel",
    "sAwMIL",
    "sMIL",
]
