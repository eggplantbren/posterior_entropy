from sampler import *
import example


runs = 100

for run_id in range(runs):
    sampler = Sampler(example.Particle, run_id)
    sampler.update_to_depth(20.0)
