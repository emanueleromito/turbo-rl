import importlib


def load_environment(env_id: str, **env_args):
    module_name = env_id.replace("-", "_").split("/")[-1]
    try:
        module = importlib.import_module(module_name)
        env_instance = module.load_environment(**env_args)
        env_instance.env_id = env_instance.env_id or env_id
        env_instance.env_args = env_instance.env_args or env_args
        return env_instance
    except ImportError as e:
        raise ValueError(
            f"Could not import '{env_id}' environment. Ensure the package for the "
            f"'{env_id}' environment is installed.") from e
