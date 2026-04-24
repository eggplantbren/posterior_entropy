import numpy as np
import numpy.random as rng
from scipy.stats import t

num_particles = 100
mcmc_steps = 1000

def randh(size):
    return 10.0**(1.5 - 3.0*np.abs(t.rvs(df=2, size=size)))*rng.randn(size)

def perturb_us(us):
    """
    Perturb some uniforms in place.
    """
    reps = 1
    if rng.rand() <= 0.5:
        reps = int(len(us)**rng.rand())
    which = rng.choice(len(us), size=reps, replace=False)
    us[which] += rng.rand(reps)
    us %= 1.0


def evolve(us, logl, model, data, threshold=np.Inf):
    for _ in range(mcmc_steps):
        proposal = us.copy()
        perturb_us(proposal)
        proposal_logl = model.log_likelihood(model.prior_transform(proposal),
                                             data)
        loga = proposal_logl - logl
        if loga >= 0.0:
            loga = 0.0
        if rng.rand() <= np.exp(loga):
            us = proposal
            logl = proposal_logl
    return [us, logl]


class Sampler:
    def __init__(self, model):
        self.model = model

        print("Generating reference particle and dataset...",
               end="", flush=True)
        self.ref_particle = rng.rand(self.model.num_params)
        self.ref_data = model.generate_data(self.ref_particle)
        print("done.", flush=True)

        print("Generating and evolving initial particle: ",
              end="", flush=True)
        particle = rng.rand(self.model.num_params)
        logl = model.log_likelihood(model.prior_transform(particle),
                                    self.ref_data)

        particles = [particle]
        for i in range(num_particles-1):
            particle, logl = evolve(particle, logl,
                                    self.model, self.ref_data)
            particles.append(particle)
        distances = [self.model.distance(self.ref_particle,
                                         p) for p in particles]
        print("done.", flush=True)

    def update(self):
        self.threshold = np.max(distances)
        print(self.threshold)

