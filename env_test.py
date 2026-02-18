from MARL_env import MultiVehiclePathPlanningEnv

env = MultiVehiclePathPlanningEnv({
  "num_vehicles": 1,
  "num_obstacles": 1,
  "map_usd": "/home/isuzu/Desktop/MapA.usd",
  "vehicle_usd": "/home/isuzu/Desktop/Truck1.usd",
  "obstacle_usd": "/home/isuzu/Desktop/Truck1.usd",
  "paths": None,
  "dt": 0.02,
  "sub_steps": 5,
  "headless": False,
  "occupancy_map_path": "/home/isuzu/Desktop/omap.png",
  "occ_map_resolution": 0.05,
  "occ_map_origin": [-49.975, -0.975],
})

print("before reset")
obs, info = env.reset()
print("after reset")
