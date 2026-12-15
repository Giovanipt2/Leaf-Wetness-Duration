"""Model registry: ``@register("name")``, one model per module, imported on demand.

Convention (checked by :func:`register`): a model lives in ``src/leafwet/models/<name>.py`` and
is registered under the same ``<name>`` as its module, which is also the name of its
``configs/models/<name>.yaml``. A teammate adds a model by creating these two files
(``<member>_<model>``); no shared file changes.

Only the requested module is imported (:func:`get_model_class`). This keeps PyTorch out of
processes that train a GBDT (on macOS the two OpenMP runtimes crash together, DEC-026), and a
broken module of one member never prevents the others' models from running.
"""

import importlib
import pkgutil
from collections.abc import Callable

from leafwet.models.base import BaseModel

_REGISTRY: dict[str, type[BaseModel]] = {}
"""Registered name → model class."""

INFRASTRUCTURE_MODULES = frozenset({"base", "registry", "fallback", "sequence_base"})
"""Modules of the package that define no model."""

MODELS_PACKAGE = "leafwet.models"
"""Package holding one module per model."""


def register[ModelT: type[BaseModel]](name: str) -> Callable[[ModelT], ModelT]:
    """Class decorator that registers a model under ``name``.

    Args:
        name: Unique model name; inside ``leafwet.models`` it must equal the module name.

    Returns:
        The decorator.

    Raises:
        ValueError: If the name is taken by another class or differs from the module name.
        TypeError: If the decorated class is not a :class:`BaseModel`.
    """

    def decorator(cls: ModelT) -> ModelT:
        """Register the class.

        Args:
            cls: Model class.

        Returns:
            The same class, with ``name`` set.
        """
        if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
            raise TypeError(f"{cls!r} must subclass BaseModel")
        package, _, module = cls.__module__.rpartition(".")
        if package == MODELS_PACKAGE and module != name:
            raise ValueError(
                f"model '{name}' must live in {MODELS_PACKAGE}.{name} (found in module '{module}')"
            )
        existing = _REGISTRY.get(name)
        if existing is not None and existing.__qualname__ != cls.__qualname__:
            raise ValueError(f"model name '{name}' is already registered by {existing.__name__}")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return decorator


def available_models() -> list[str]:
    """Names of the model modules of the package, without importing them.

    Returns:
        Sorted module (= model) names.
    """
    import leafwet.models as package

    names = {
        module.name
        for module in pkgutil.iter_modules(package.__path__)
        if module.name not in INFRASTRUCTURE_MODULES
    }
    return sorted(names | set(_REGISTRY))


def get_model_class(name: str) -> type[BaseModel]:
    """Import (if needed) and return a registered model.

    Args:
        name: Model name.

    Returns:
        The model class.

    Raises:
        KeyError: If no module or registered class has this name.
        ImportError: If the model module exists but fails to import.
    """
    if name not in _REGISTRY:
        module_name = f"{MODELS_PACKAGE}.{name}"
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name != module_name:
                raise
            raise KeyError(
                f"unknown model '{name}'; available models: {available_models()}"
            ) from error
    if name not in _REGISTRY:
        raise KeyError(f"module {MODELS_PACKAGE}.{name} does not register a model named '{name}'")
    return _REGISTRY[name]
