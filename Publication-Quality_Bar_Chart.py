import matplotlib.pyplot as plt
import numpy as np

terrains = [
    'Flat',
    'Rough',
    'Slope',
    'Stairs',
    'Obstacles'
]

baseline = [98,74,68,55,49]
random_fault = [99,83,79,70,66]
proposed = [100,92,89,84,81]

x = np.arange(len(terrains))
width = 0.25

plt.figure(figsize=(8,5))

plt.bar(x-width, baseline, width, label='Baseline PPO')
plt.bar(x, random_fault, width, label='Random Fault Training')
plt.bar(x+width, proposed, width, label='Proposed Method')

plt.ylabel('Success Rate (%)')
plt.xlabel('Terrain Type')
plt.xticks(x, terrains)
plt.ylim([0,110])
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('terrain_success_rate.pdf')
plt.savefig('terrain_success_rate.png', dpi=300)
plt.show()
