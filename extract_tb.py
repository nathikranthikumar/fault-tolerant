from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import pandas as pd

log_file = "/home/kranthi/legged_gym/logs/a1/Jun01_10-14-09_/events.out.tfevents.1780308851.kranthi.3894.0"

ea = EventAccumulator(log_file)
ea.Reload()

print("Available scalars:")
print(ea.Tags()["scalars"])

for tag in ea.Tags()["scalars"]:
    events = ea.Scalars(tag)

    df = pd.DataFrame({
        "step": [e.step for e in events],
        "value": [e.value for e in events]
    })

    filename = tag.replace("/", "_") + ".csv"
    df.to_csv(filename, index=False)

    print(f"Saved {filename}")
