"""Setup code shared by training and evaluation.

Takes the setup part of SONIC's eval_agent_trl.py and adds the tote to the
scene. $SONIC_CARRY is the folder that install.sh filled.
"""
import os
from pathlib import Path

REPO = Path(os.environ["SONIC_CARRY"]) / "repo" / "gear_sonic"
source = (REPO / "eval_agent_trl.py").read_text()
head, _ = source.split('    global_step = checkpoint["state"].global_step\n    exported_policy_path', 1)

SCENE = '''
    from gear_sonic.envs.manager_env import modular_tracking_env_cfg as scene_module
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    original_init = scene_module.MySceneCfg.__init__

    # A tote: a body that hangs between the hands and a wider rim that rests on them.
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema
    tote = os.path.join(os.environ["SONIC_CARRY"], "tote.usda")
    stage = Usd.Stage.CreateNew(tote) if not os.path.exists(tote) else Usd.Stage.Open(tote)
    stage.GetRootLayer().Clear()
    root = UsdGeom.Xform.Define(stage, "/Tote")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(2.5)
    material = UsdShade.Material.Define(stage, "/Tote/grip")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(1.0)
    physics.CreateDynamicFrictionAttr(1.0)
    width = float(os.environ.get("BODY_WIDTH", 0.20))
    parts = {"rim": ((float(os.environ.get("RIM_DEPTH", 0.22)), 0.50, 0.02), (0.0, 0.0, 0.0)), "body": ((0.20, width, 0.18), (0.0, 0.0, -0.10))}
    for name, (size, pos) in parts.items():
        cube = UsdGeom.Cube.Define(stage, f"/Tote/{name}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*pos))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.6, 0.4, 0.2)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material, materialPurpose="physics")
    stage.GetRootLayer().Save()

    def scene_with_box(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.carry_box = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/CarryBox",
            spawn=sim_utils.UsdFileCfg(
                usd_path=tote,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
                mass_props=sim_utils.MassPropertiesCfg(mass=2.5),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0, 0.0, 1.0)),
        )

    scene_module.MySceneCfg.__init__ = scene_with_box
    with omegaconf.open_dict(config):
        for key in list(config.manager_env.events):
            if not key.startswith("_"):
                config.manager_env.events[key] = None
        for key in list(config.manager_env.terminations):
            if not key.startswith("_"):
                config.manager_env.terminations[key] = None
    env = train_agent_trl.create_manager_env(config, device, args_cli)
'''
head = head.replace("    env = train_agent_trl.create_manager_env(config, device, args_cli)\n", SCENE, 1)

