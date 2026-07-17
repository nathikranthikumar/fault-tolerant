import matplotlib.pyplot as plt

severity = [1.0,0.8,0.5,0.2,0.0]

healthy_policy = [11.2,8.5,5.3,2.4,0.8]
fault_aware = [10.8,10.1,9.2,7.6,5.8]

plt.figure(figsize=(8,5))

plt.plot(
    severity,
    healthy_policy,
    marker='o',
    linewidth=2,
    label='Healthy-Trained PPO'
)

plt.plot(
    severity,
    fault_aware,
    marker='s',
    linewidth=2,
    label='Fault-Aware PPO (Proposed)'
)

plt.xlabel('Fault Severity')
plt.ylabel('Average Episode Return')
plt.title('Healthy vs Fault-Aware Policy Comparison')

plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()

plt.gca().invert_xaxis()

plt.tight_layout()

plt.savefig('healthy_vs_faultaware.pdf')
plt.savefig('healthy_vs_faultaware.png', dpi=300)

plt.show()
