"""Write SLAM and Nav2 parameters: the Jazzy defaults with the changes for this robot."""

import sys
from pathlib import Path

import yaml

SHARE = Path("/opt/ros/jazzy/share")
FOOTPRINT = "[[0.57, 0.315], [0.57, -0.315], [-0.2, -0.315], [-0.2, 0.315]]"   # robot and tote


def set_sim_time(node):
    if isinstance(node, dict):
        if "ros__parameters" in node:
            node["ros__parameters"]["use_sim_time"] = True
        for value in node.values():
            set_sim_time(value)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)

    nav = yaml.safe_load((SHARE / "nav2_bringup/params/nav2_params.yaml").read_text())
    nav["amcl"]["ros__parameters"].update(
        base_frame_id="base_link", set_initial_pose=True,
        initial_pose={"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
        laser_max_range=12.0, update_min_d=0.1, update_min_a=0.1,
        # The pallet and the AGV are not in the map: skip beams that disagree with it.
        laser_model_type="likelihood_field_prob", do_beamskip=True, max_beams=180, sigma_hit=0.1,
        # The aisle repeats every rack bay, so trust the odometry and keep the particles close.
        alpha1=0.05, alpha2=0.05, alpha3=0.05, alpha4=0.05)
    nav["bt_navigator"]["ros__parameters"]["default_server_timeout"] = 2000   # ms; 20 aborts goals
    controller = nav["controller_server"]["ros__parameters"]
    controller["general_goal_checker"].update(xy_goal_tolerance=0.2, yaw_goal_tolerance=6.3)
    mppi = controller["FollowPath"]
    mppi.update(vx_max=0.45, vx_min=0.0, wz_max=0.8, vy_max=0.0, visualize=False, batch_size=1000)
    mppi["CostCritic"]["consider_footprint"] = True
    for name in ("local_costmap", "global_costmap"):
        costmap = nav[name][name]["ros__parameters"]
        del costmap["robot_radius"]
        costmap["footprint"] = FOOTPRINT
        costmap["inflation_layer"].update(inflation_radius=0.7, cost_scaling_factor=6.0)
    nav["local_costmap"]["local_costmap"]["ros__parameters"].update(width=4, height=4)
    nav["velocity_smoother"]["ros__parameters"].update(max_velocity=[0.45, 0.0, 0.8], min_velocity=[0.0, 0.0, -0.8])
    monitor = nav["collision_monitor"]["ros__parameters"]
    monitor["base_frame_id"] = "base_link"
    monitor["scan"]["min_height"] = -1.0   # the scan frame is at floor height
    set_sim_time(nav)
    (out / "nav2.yaml").write_text(yaml.safe_dump(nav, sort_keys=False))

    slam = yaml.safe_load((SHARE / "slam_toolbox/config/mapper_params_online_async.yaml").read_text())
    slam["slam_toolbox"]["ros__parameters"].update(
        base_frame="base_link", max_laser_range=12.0, minimum_travel_distance=0.2,
        minimum_time_interval=0.2, map_update_interval=1.0)
    set_sim_time(slam)
    (out / "slam.yaml").write_text(yaml.safe_dump(slam, sort_keys=False))


if __name__ == "__main__":
    main()
