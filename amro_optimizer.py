import numpy as np
import random
import math

class AMRO:
    def __init__(self, obj_func, bounds, pop_size=30, max_iter=100):
        """
        Hybrid Addax-Manta Ray Optimization (A-MRO) Algorithm.
        
        Args:
            obj_func: Function to minimize.
            bounds: List of tuples (min, max) for each dimension.
            pop_size: Population size.
            max_iter: Maximum iterations.
        """
        self.obj_func = obj_func
        self.bounds = np.array(bounds)
        self.dim = len(bounds)
        self.pop_size = pop_size
        self.max_iter = max_iter
        
        # Initialize population
        self.pop = np.random.uniform(self.bounds[:, 0], self.bounds[:, 1], (self.pop_size, self.dim))
        self.fitness = np.full(self.pop_size, float('inf'))
        
        # Best solution found so far
        self.best_solution = None
        self.best_fitness = float('inf')
        
        # Evaluate initial population
        self._evaluate_population()

    def _evaluate_population(self):
        for i in range(self.pop_size):
            # Clip to bounds
            self.pop[i] = np.clip(self.pop[i], self.bounds[:, 0], self.bounds[:, 1])
            
            fit = self.obj_func(self.pop[i])
            self.fitness[i] = fit
            
            if fit < self.best_fitness:
                self.best_fitness = fit
                self.best_solution = self.pop[i].copy()

    def optimize(self):
        print(f"Starting A-MRO Optimization for {self.max_iter} iterations...")
        
        for t in range(self.max_iter):
            # Sort population by fitness for rank-based logic if needed
            sorted_indices = np.argsort(self.fitness)
            self.pop = self.pop[sorted_indices]
            self.fitness = self.fitness[sorted_indices]
            
            # Update best again just in case
            if self.fitness[0] < self.best_fitness:
                self.best_fitness = self.fitness[0]
                self.best_solution = self.pop[0].copy()
                
            print(f"Iteration {t+1}/{self.max_iter}, Best Fitness: {self.best_fitness:.6f}")
            
            # Hybrid Update Loop
            for i in range(self.pop_size):
                if random.random() < 0.5:
                    self._update_mrfo(i, t)
                else:
                    self._update_aoa(i, t)
            
            # Limit check
            self.pop = np.clip(self.pop, self.bounds[:, 0], self.bounds[:, 1])
            
            # Apply Somersault Foraging (MRFO) - Global check
            self._somersault_foraging(t)
            
            # Evaluate new positions
            self._evaluate_population()
            
        return self.best_solution, self.best_fitness

    def _update_mrfo(self, i, t):
        """Manta Ray Foraging Optimization Update (Chain / Cyclone)"""
        r = random.random()
        coef = t / self.max_iter
        
        if r < 0.5: 
            # Cyclone Foraging
            beta = 2 * math.exp(r * (self.max_iter - t + 1) / self.max_iter) * math.sin(2 * math.pi * r)
            if (t / self.max_iter) < random.random():
                # Explore
                rand_idx = random.randint(0, self.pop_size - 1)
                rand_pos = self.pop[rand_idx]
                
                if i == 0:
                     self.pop[i] = rand_pos + r * (rand_pos - self.pop[i]) + beta * (rand_pos - self.pop[i])
                else:
                     self.pop[i] = rand_pos + r * (self.pop[i-1] - self.pop[i]) + beta * (rand_pos - self.pop[i])
            else:
                # Exploit
                if i == 0:
                    self.pop[i] = self.best_solution + r * (self.best_solution - self.pop[i]) + beta * (self.best_solution - self.pop[i])
                else:
                    self.pop[i] = self.best_solution + r * (self.pop[i-1] - self.pop[i]) + beta * (self.best_solution - self.pop[i])
        else:
            # Chain Foraging
            alpha = 2 * r * math.sqrt(abs(math.log(r)))
            if i == 0:
                self.pop[i] = self.pop[i] + r * (self.best_solution - self.pop[i]) + alpha * (self.best_solution - self.pop[i])
            else:
                self.pop[i] = self.pop[i] + r * (self.pop[i-1] - self.pop[i]) + alpha * (self.best_solution - self.pop[i])

    def _somersault_foraging(self, t):
        """Somersault Foraging (MRFO)"""
        S = 2
        for i in range(self.pop_size):
            r2 = random.random()
            r3 = random.random()
            self.pop[i] = self.pop[i] + S * (r2 * self.best_solution - r3 * self.pop[i])

    def _update_aoa(self, i, t):
        """Addax Optimization Algorithm Update (Foraging / Digging)"""
        # AOA typically relies on 'exploration' vs 'exploitation' phases
        # Simplifying based on general metaheuristic concepts as AOA specific papers are complex to fully replicate without explicit code
        
        r1 = random.random()
        r2 = random.random()
        
        # Exploration Phase (Foraging)
        if r1 > 0.5:
             # Random search direction
             rand_idx = random.randint(0, self.pop_size - 1)
             self.pop[i] = self.pop[i] + r2 * (self.pop[rand_idx] - self.pop[i])
        # Exploitation Phase (Digging)
        else:
             # Local refinement around best
             self.pop[i] = self.pop[i] + (2 * r2 - 1) * (self.best_solution - self.pop[i])

if __name__ == "__main__":
    # Test with Sphere function
    def sphere(x):
        return np.sum(x**2)
    
    bounds = [(-10, 10), (-10, 10), (-10, 10)]
    optimizer = AMRO(sphere, bounds, pop_size=10, max_iter=20)
    best_sol, best_fit = optimizer.optimize()
    print(f"Optimal Solution: {best_sol}")
    print(f"Optimal Fitness: {best_fit}")
