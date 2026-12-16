import os
from pathlib import Path
from .config import MODEL_WEIGHT, ModelSettings

def model_factory(settings=ModelSettings(), device='cpu', model_path=MODEL_WEIGHT):
    """TabPFNの準備"""
    model_path = Path(model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError('TabPFN 3.5の重みがありません')

    os.environ['TABPFN_NO_BROWSER'] = '1'

    #lazy import
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    torch.set_num_threads(settings.torch_threads)

    def create():
        return TabPFNRegressor.create_default_for_version(
            ModelVersion.V3_5,
            model_path          =str(model_path),
            n_estimators        =settings.n_estimators,
            random_state        =settings.random_state,
            device              =device,
            fit_mode            ='fit_with_cache',
            memory_saving_mode  =True,
            n_preprocessing_jobs=settings.n_preprocessing_jobs
        )

    return create
