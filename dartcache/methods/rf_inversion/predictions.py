"""Frozen RF-Inversion prediction definitions."""


def canonical_inversion_prediction(unconditional, conditional, gamma):
    return unconditional + gamma * (conditional - unconditional)


def canonical_denoising_prediction(noise_prediction, conditional_velocity, eta_t):
    velocity = -noise_prediction + eta_t * (conditional_velocity + noise_prediction)
    return -velocity
