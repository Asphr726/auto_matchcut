"""Morph match cut: join two videos with an object-centric morph at a matched subject.

    from matchcut_morph import load_config, render_morph_pair
    report = render_morph_pair(load_config("pair.json"), "out/")

or from the shell: ``matchcut-morph --help``.
"""
__version__ = "0.2.0"


def __getattr__(name):  # lazy: keeps ``import matchcut_morph`` light
    if name == "render_morph_pair":
        from .renderer import render_morph_pair
        return render_morph_pair
    if name in ("load_config", "config_from_dict", "ConfigError"):
        from . import config
        return {"load_config": config.load, "config_from_dict": config.from_dict, "ConfigError": config.ConfigError}[name]
    raise AttributeError(name)
