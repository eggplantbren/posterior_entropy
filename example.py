import numpy as np
import numpy.random as rng
from scipy.special import gammaln
from scipy.stats import binom
from utils import randh

num_params = 1

# Binomial number of trials parameter for the example.
N = 100

class Particle:
    def __init__(self):
        self.us = rng.rand(num_params)
        self.prior_transform()


    def perturb(self):
        """
        Perturb the particle in place. You shouldn't need to edit this.
        """
        reps = 1
        if rng.rand() <= 0.5:
            reps = int(len(self.us)**rng.rand())
        which = rng.choice(len(self.us), size=reps, replace=False)
        self.us[which] += randh(reps)
        self.us %= 1.0
        self.prior_transform()

    def log_likelihood(self, data):
        """
        Log likelihood as in standard NS,
        but with the data passed in, as there will be different datasets.
        """
        theta = self.params[0]
        x = data
        logl = 0.0
        logl += gammaln(N + 1) - gammaln(x + 1) - gammaln(N + x - 1)
        logl += x*np.log(self.params[0]) + (N - x)*np.log(1.0 - theta)
        return logl

    def prior_transform(self):
        """
        Prior transform as in standard NS,
        for the parameters only.
        """
        self.params = np.empty(num_params)
        self.params[0] = self.us[0]

    def generate_data(self):
        """
        Generate a dataset.
        """
        theta = self.params[0]
        data = binom.rvs(N, theta)
        return data

    def distance(self, other):
        """
        Distance to another particle in parameter space.
        """
        return np.abs(self.params[0] - other.params[0])

