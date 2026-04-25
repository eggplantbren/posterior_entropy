import copy
import numpy as np
import numpy.random as rng
from scipy.stats import t

num_particles = 100
mcmc_steps = 1000


def evolve(particle, logl, distance, ref_particle, ref_data, threshold=np.Inf):
    accepts = 0
    for _ in range(mcmc_steps):
        proposal = copy.deepcopy(particle)
        proposal.perturb()
        proposal_logl = proposal.log_likelihood(ref_data)
        proposal_distance = proposal.distance(ref_particle)
        loga = proposal_logl - logl
        if loga >= 0.0:
            loga = 0.0
        if rng.rand() <= np.exp(loga) \
             and proposal_distance < threshold:
            particle = proposal
            logl = proposal_logl
            distance = proposal_distance
            accepts += 1
    return [particle, logl, distance, accepts]


class Sampler:
    def __init__(self, Particle, run_id):
        self.run_id = run_id
        if run_id == 0:
            self.outfile = open("output.csv", "w")
            self.outfile.write("run_id,iteration,depth,distance\n")
            self.outfile.flush()
        else:
            self.outfile = open("output.csv", "a")

        print(f"Run ID {self.run_id}. Generating reference particle and dataset...",
               end="", flush=True)
        self.ref_particle = Particle()
        self.ref_data = self.ref_particle.generate_data()
        print("done.", flush=True)

        print("Exploring posterior...",
              end="", flush=True)

        particle = copy.deepcopy(self.ref_particle)
        logl = particle.log_likelihood(self.ref_data)
        distance = particle.distance(self.ref_particle)

        self.particles = []
        self.logls = []
        self.distances = []
        total_accepts = 0
        for i in range(num_particles):
            particle, logl, distance, accepts = evolve(particle, logl, distance,
                                             self.ref_particle, self.ref_data)
            total_accepts += accepts
            self.particles.append(particle)
            self.logls.append(logl)
            self.distances.append(distance)
        self.distances = [p.distance(self.ref_particle) for p in self.particles]
        self.iteration = 0

        acceptance_rate = total_accepts/(num_particles*mcmc_steps)
        print(f"done. Acceptance rate = {acceptance_rate}.\n",
              flush=True)


    def update_to_depth(self, depth):

        self.iterations = int(depth*num_particles)
        for _ in range(self.iterations):
            self.update()

        self.outfile.close()

    def update(self):
        self.iteration += 1

        worst = np.argmax(self.distances)
        self.threshold = self.distances[worst]
        depth = self.iteration/num_particles
        print(f"Run ID {self.run_id}, Iteration {self.iteration}/{self.iterations}. Depth = {depth} nats.")
        print(f"Distance threshold = {self.threshold}", flush=True)
        self.outfile.write(str(self.run_id) + "," + str(self.iteration) + "," \
                                + str(depth) + "," + str(self.threshold) + "\n")
        self.outfile.flush()

        # Clone a survivor
        if num_particles > 1:
            while True:
                clone = rng.randint(num_particles)
                if clone != worst:
                    break
            self.particles[worst] = self.particles[clone]
            self.logls[worst]     = self.logls[clone]
            self.distances[worst] = self.distances[clone]

        # Do MCMC
        print(f"Generating replacement particle...", flush=True, end="")
        self.particles[worst], self.logls[worst], self.distances[worst], accepts \
            = evolve(self.particles[worst], self.logls[worst], self.distances[worst],
                     self.ref_particle, self.ref_data, self.threshold)
        self.distances[worst] = self.particles[worst].distance(self.ref_particle)
        print(f"done. Acceptance rate = {accepts}/{mcmc_steps}.\n", flush=True)

