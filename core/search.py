import random
import copy
from core.profiler import ResourceProfiler

class EvolutionarySearcher:
    def __init__(self, supernet, tier_name, generations=5, pop_size=10):
        self.supernet = supernet
        self.tier = tier_name
        self.profiler = ResourceProfiler()
        self.generations = generations
        self.pop_size = pop_size
        self.n_blocks = len(supernet.cfgs)

    def search(self):
        # 1. Initialize Population (Random configs)
        population = []
        for _ in range(self.pop_size):
            # Random boolean list
            cfg = [random.choice([True, False]) for _ in range(self.n_blocks)]
            population.append(cfg)

        for gen in range(self.generations):
            # 2. Evaluate Fitness
            valid_pop = []
            for cfg in population:
                flops = self.profiler.estimate_flops(self.supernet, cfg)
                is_valid = self.profiler.check_constraint(flops, self.tier)
                
                if is_valid:
                    # In a real scenario, we would run inference to get accuracy.
                    # Here, simpler config (fewer blocks) = lower score, 
                    # so we maximize FLOPs within the limit (proxy for accuracy)
                    score = flops 
                    valid_pop.append((score, cfg))
            
            # Sort by score (High to Low)
            valid_pop.sort(key=lambda x: x[0], reverse=True)
            
            # If no valid configs found, create new random ones
            if not valid_pop:
                population = [[random.choice([True, False]) for _ in range(self.n_blocks)] 
                              for _ in range(self.pop_size)]
                continue

            # Keep top 50% (Elites)
            elites = [x[1] for x in valid_pop[:self.pop_size // 2]]
            
            # 3. Crossover & Mutation
            next_gen = elites[:]
            while len(next_gen) < self.pop_size:
                # Crossover
                parent1 = random.choice(elites)
                parent2 = random.choice(elites)
                child = parent1[:]
                split = random.randint(1, self.n_blocks-1)
                child[split:] = parent2[split:]
                
                # Mutation (Flip one bit)
                if random.random() < 0.2:
                    idx = random.randint(0, self.n_blocks-1)
                    child[idx] = not child[idx]
                
                next_gen.append(child)
            
            population = next_gen
            print(f"Gen {gen+1}: Best Score (FLOPs) = {valid_pop[0][0]:.0f}")

        # Return best config
        return valid_pop[0][1]