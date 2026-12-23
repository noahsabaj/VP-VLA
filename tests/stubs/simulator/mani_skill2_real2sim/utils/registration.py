REGISTERED = {}


def register_env(name, max_episode_steps):
    def keep(cls):
        REGISTERED[name] = cls
        return cls

    return keep
