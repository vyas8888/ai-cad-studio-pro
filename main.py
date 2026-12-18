import ast
import io
import json
import math
import os
import platform
import re
import secrets
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict, deque
from datetime import datetime
from threading import Lock
from typing import Literal, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from google import genai
from google.genai import types as genai_types
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

app = FastAPI(title="AI CAD Studio Pro Backend", version="2.0.0")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
gemini_client = (
    genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=genai_types.HttpOptions(
            timeout=45000,
            retry_options=genai_types.HttpRetryOptions(attempts=1),
        ),
    )
    if GEMINI_API_KEY
    else None
)
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite") or "gemini-3.5-flash-lite"
ALLOWED_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
]
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-4-hydrogen",
]

# ---------- AUTH ----------
TUNNEL_MODE = os.getenv("TUNNEL_MODE", "off").strip().lower() == "on"
AUTH_USER = os.getenv("CAD_AUTH_USER", "admin")
AUTH_PASS = os.getenv("CAD_AUTH_PASS", "changeme123")
_security = HTTPBasic(auto_error=False)


def require_auth(credentials: Optional[HTTPBasicCredentials] = Depends(_security)):
    if not TUNNEL_MODE:
        return
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
            headers={"WWW-Authenticate": 'Basic realm="CAD App"'},
        )
    ok_user = secrets.compare_digest(credentials.username.encode(), AUTH_USER.encode())
    ok_pass = secrets.compare_digest(credentials.password.encode(), AUTH_PASS.encode())
    if not (ok_user and ok_pass):
        raise HTTPException(
            status_code=401,
            detail="Invalid credentials.",
            headers={"WWW-Authenticate": 'Basic realm="CAD App"'},
        )


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- PATHS & CLOUD SETTINGS ----------
IS_WINDOWS = platform.system().lower() == "windows"
DEFAULT_CAD_FOLDER = r"C:\Users\Alok\Desktop\Cad-project" if IS_WINDOWS else os.path.join(BASE_DIR, "cad_data")
CAD_FOLDER = os.getenv("CAD_FOLDER", DEFAULT_CAD_FOLDER)
OUTPUT_FOLDER = os.getenv("OUTPUT_FOLDER", os.path.join(CAD_FOLDER, "Dynamic_Output"))
JSON_FILE = os.path.join(CAD_FOLDER, "design_input.json")
STATUS_FILE = os.path.join(CAD_FOLDER, "last_generation_status.json")

_detected_fc_cmd = shutil.which("freecadcmd") or shutil.which("FreeCADCmd") or (
    r"C:\Users\Alok\Downloads\FreeCAD 26.3\bin\freecadcmd.exe" if IS_WINDOWS else "/usr/bin/freecadcmd"
)
FREECAD_CMD = os.getenv("FREECAD_CMD", _detected_fc_cmd)
FREECAD_EXE = os.getenv(
    "FREECAD_EXE",
    r"C:\Users\Alok\Downloads\FreeCAD 26.3\bin\freecad.exe" if IS_WINDOWS else _detected_fc_cmd,
)
_macro_sub = os.path.join(BASE_DIR, "macros", "Dynamic_CAD_Generator.FCMacro")
_macro_flat = os.path.join(BASE_DIR, "Dynamic_CAD_Generator.FCMacro")
MACRO_FILE = os.getenv(
    "MACRO_FILE",
    _macro_sub if os.path.isfile(_macro_sub) else _macro_flat,
)
FALLBACK_MACRO_FILE = (
    r"C:\Users\Alok\AppData\Roaming\FreeCAD"
    r"\v1-1\Macro\API_CAD_Integration.FCMacro"
)

PUBLIC_MODE = os.getenv("PUBLIC_MODE", "off").strip().lower() in ("on", "true", "1")
ALLOW_DELETE = os.getenv("ALLOW_DELETE", "false" if PUBLIC_MODE else "true").strip().lower() in ("on", "true", "1")
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "15" if PUBLIC_MODE else "0"))
_rate_buckets: dict[str, deque] = defaultdict(deque)
_rate_lock = Lock()
cad_lock = Lock()


def check_rate_limit(request: Request):
    if RATE_LIMIT_PER_MIN <= 0:
        return
    forwarded = request.headers.get("x-forwarded-for", "")
    client_ip = forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "unknown")
    now = time.monotonic()
    with _rate_lock:
        bucket = _rate_buckets[client_ip]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT_PER_MIN:
            raise HTTPException(429, f"Rate limit exceeded ({RATE_LIMIT_PER_MIN} requests/minute). Please wait a moment.")
        bucket.append(now)


# ---------- PYDANTIC MODELS ----------
class Hole(BaseModel):
    radius: float = Field(gt=0)
    x: float
    y: Optional[float] = None
    z: Optional[float] = None


class Slot(BaseModel):
    length: float = Field(gt=0)
    width: float = Field(gt=0)
    x: float
    y: float
    radius: Optional[float] = Field(default=None, gt=0)


class FrontCutout(BaseModel):
    x: float
    z: float
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    depth: float = Field(gt=0)
    face: Literal["front", "back"] = "front"


class FingerCavity(BaseModel):
    enabled: bool = False
    width: float = Field(default=15.0, gt=0)
    height: float = Field(default=12.0, gt=0)


class AdditiveShape(BaseModel):
    type: Literal["cylinder", "cone", "sphere"]
    x: float
    y: float
    z: float
    radius: Optional[float] = None
    radius1: Optional[float] = None
    radius2: Optional[float] = None
    height: Optional[float] = None


class BossFeature(BaseModel):
    axis: Literal["x", "y", "z"] = "z"
    direction: Literal["+", "-"] = "+"
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    outer_radius: float = Field(gt=0)
    inner_radius: float = Field(default=0.0, ge=0)
    height: float = Field(gt=0)
    hole_depth: Optional[float] = Field(default=None, gt=0)


class RibFeature(BaseModel):
    axis: Literal["x", "y"] = "x"
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    length: float = Field(gt=0)
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    tapered: bool = True


class DraftSettings(BaseModel):
    enabled: bool = False
    angle: float = Field(default=1.5, gt=0, lt=45)
    neutral_face: Literal["front", "back", "bottom", "top"] = "front"


class TaperSettings(BaseModel):
    enabled: bool = False
    scale: float = Field(default=0.85, ge=0.1, le=3.0)
    axis: Literal["x", "y", "z"] = "z"


class ShellSettings(BaseModel):
    enabled: bool = False
    wall_thickness: float = Field(default=3.0, gt=0)
    open_face: Literal["back", "front", "top", "bottom", "left", "right", "both", "none"] = "back"


class FilletSettings(BaseModel):
    enabled: bool = False
    radius: float = Field(default=2.0, gt=0, le=50)
    target: Literal["outer", "vertical", "top", "bottom"] = "outer"


class ChamferSettings(BaseModel):
    enabled: bool = False
    distance: float = Field(default=1.0, gt=0, le=50)
    target: Literal["outer", "vertical", "top", "bottom", "open_rim"] = "open_rim"


class PatternFeature(BaseModel):
    type: Literal["linear", "circular"] = "linear"
    feature: Literal["hole", "front_cutout", "slot"] = "hole"
    plane: Literal["xy", "xz"] = "xz"
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    radius: Optional[float] = Field(default=None, gt=0)
    width: Optional[float] = Field(default=None, gt=0)
    height: Optional[float] = Field(default=None, gt=0)
    length: Optional[float] = Field(default=None, gt=0)
    depth: Optional[float] = Field(default=None, gt=0)
    slot_radius: Optional[float] = Field(default=None, gt=0)
    count_1: int = Field(default=3, ge=1, le=200)
    spacing_1: float = 10.0
    count_2: int = Field(default=1, ge=1, le=200)
    spacing_2: float = 0.0
    center_x: float = 0.0
    center_2: float = 0.0
    pattern_radius: Optional[float] = Field(default=None, gt=0)
    count: int = Field(default=6, ge=2, le=200)
    start_angle: float = 0.0
    total_angle: float = Field(default=360.0, gt=0, le=360.0)


class MirrorSettings(BaseModel):
    enabled: bool = False
    planes: list[Literal["x", "y", "z"]] = Field(default_factory=lambda: ["x"])
    include_holes: bool = True
    include_slots: bool = True
    include_cutouts: bool = True
    include_advanced_holes: bool = True
    include_additives: bool = True
    include_extrude: bool = True
    include_cut: bool = True
    include_revolve: bool = True
    include_bosses: bool = True
    include_ribs: bool = True


class ExtrudeFeature(BaseModel):
    profile: Literal["rectangle", "circle", "polygon"] = "rectangle"
    operation: Literal["add", "subtract"] = "add"
    axis: Literal["x", "y", "z"] = "z"
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    depth: float = Field(gt=0)
    width: Optional[float] = Field(default=None, gt=0)
    height: Optional[float] = Field(default=None, gt=0)
    radius: Optional[float] = Field(default=None, gt=0)
    points: list[list[float]] = Field(default_factory=list)


class RevolveFeature(BaseModel):
    operation: Literal["add", "subtract"] = "add"
    axis: Literal["x", "y", "z"] = "z"
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    angle: float = Field(default=360.0, gt=0, le=360.0)
    profile: list[list[float]] = Field(default_factory=list)


class AdvancedHole(BaseModel):
    hole_type: Literal["counterbore", "countersink", "threaded"] = "counterbore"
    axis: Literal["x", "y", "z"] = "z"
    direction: Literal["+", "-"] = "+"
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    radius: float = Field(gt=0)
    depth: float = Field(gt=0)
    cb_radius: Optional[float] = Field(default=None, gt=0)
    cb_depth: Optional[float] = Field(default=None, gt=0)
    cs_radius: Optional[float] = Field(default=None, gt=0)
    cs_angle: float = Field(default=90.0, ge=30.0, le=150.0)
    pitch: float = Field(default=0.7, gt=0)
    nominal_radius: Optional[float] = Field(default=None, gt=0)


class Features(BaseModel):
    draft: DraftSettings = Field(default_factory=DraftSettings)
    taper: TaperSettings = Field(default_factory=TaperSettings)
    shell: ShellSettings = Field(default_factory=ShellSettings)
    holes: list[Hole] = Field(default_factory=list)
    slots: list[Slot] = Field(default_factory=list)
    front_cutouts: list[FrontCutout] = Field(default_factory=list)
    finger_cavity: Optional[FingerCavity] = None
    advanced_holes: list[AdvancedHole] = Field(default_factory=list)
    patterns: list[PatternFeature] = Field(default_factory=list)
    mirror: MirrorSettings = Field(default_factory=MirrorSettings)
    extrude: list[ExtrudeFeature] = Field(default_factory=list)
    cut: list[ExtrudeFeature] = Field(default_factory=list)
    revolve: list[RevolveFeature] = Field(default_factory=list)
    additive_shapes: list[AdditiveShape] = Field(default_factory=list)
    bosses: list[BossFeature] = Field(default_factory=list)
    ribs: list[RibFeature] = Field(default_factory=list)
    fillet: FilletSettings = Field(default_factory=FilletSettings)
    chamfer: ChamferSettings = Field(default_factory=ChamferSettings)


class CADDesign(BaseModel):
    mode: Literal["parametric"] = "parametric"
    design_name: str = "My_CAD_Model"
    shape: Literal["box", "cylinder"]
    dimensions: dict[str, float]
    unit: Literal["mm"] = "mm"
    features: Features = Field(default_factory=Features)


class ScriptCADDesign(BaseModel):
    mode: Literal["freecad_script"] = "freecad_script"
    design_name: str = "Custom_CAD_Part"
    unit: Literal["mm"] = "mm"
    script: str = Field(min_length=20, max_length=30000)
    allow_multi_solid: bool = False
    auto_layout: bool = True
    part_spacing: float = 12.0
    design_notes: Optional[str] = None


class BoxDesign(BaseModel):
    design_name: str = "My_CAD_Box"
    length: float = Field(gt=0)
    width: float = Field(gt=0)
    height: float = Field(gt=0)


class DesignPrompt(BaseModel):
    prompt: str = Field(min_length=3, max_length=8000)
    model: Optional[str] = None
    current_design: Optional[dict] = None
    force_mode: Optional[Literal["auto", "parametric", "freecad_script", "multi_part"]] = "auto"


# ---------- VALIDATION & AST SECURITY ----------
def _targets_overlap(ft, ct, shell_on, open_face):
    if ft == ct:
        return True
    if ft == "outer" and ct in ("vertical", "top", "bottom"):
        return True
    if ct == "outer" and ft in ("vertical", "top", "bottom"):
        return True
    if shell_on and open_face != "none" and ct == "open_rim" and ft == open_face:
        return True
    return False


def validate_design_data(data, status_code):
    shape = data["shape"]
    dims = data["dimensions"]
    f = data["features"]
    draft = f.get("draft", {})
    taper = f.get("taper", {})
    shell = f.get("shell", {})
    fillet = f.get("fillet", {})
    chamfer = f.get("chamfer", {})

    if draft.get("enabled") and taper.get("enabled"):
        raise HTTPException(status_code, "Enable either Draft or Taper, not both.")

    if shape == "box":
        for k in ("length", "width", "height"):
            if not math.isfinite(dims.get(k, 0)) or dims.get(k, 0) <= 0:
                raise HTTPException(status_code, "Box requires positive finite length, width and height.")
    else:
        for k in ("radius", "height"):
            if not math.isfinite(dims.get(k, 0)) or dims.get(k, 0) <= 0:
                raise HTTPException(status_code, "Cylinder requires positive finite radius and height.")
        if any([f.get("slots"), f.get("front_cutouts")]):
            raise HTTPException(status_code, "Slots and front_cutouts are box-only.")
        if f.get("finger_cavity") and f["finger_cavity"].get("enabled"):
            raise HTTPException(status_code, "finger_cavity is box-only.")

    shell_on = bool(shell.get("enabled"))
    open_face = shell.get("open_face", "back" if shape == "box" else "top")
    if fillet.get("enabled") and chamfer.get("enabled"):
        if _targets_overlap(fillet["target"], chamfer["target"], shell_on, open_face):
            raise HTTPException(status_code, "Fillet and Chamfer targets overlap. Use non-overlapping targets.")
    if chamfer.get("enabled") and chamfer["target"] == "open_rim":
        if not shell_on or open_face == "none":
            raise HTTPException(status_code, "chamfer open_rim requires shell enabled with an open face.")
        if chamfer["distance"] >= shell.get("wall_thickness", 0):
            raise HTTPException(status_code, "open_rim chamfer distance must be less than wall_thickness.")

    for i, item in enumerate(f.get("additive_shapes", []), 1):
        kind = item["type"]
        if kind == "cylinder" and (not item.get("radius") or not item.get("height")):
            raise HTTPException(status_code, f"Additive cylinder {i} requires radius and height.")
        if kind == "cone" and (item.get("radius1") is None or item.get("radius2") is None):
            raise HTTPException(status_code, f"Additive cone {i} requires radius1 and radius2.")
        if kind == "sphere" and not item.get("radius"):
            raise HTTPException(status_code, f"Additive sphere {i} requires radius.")


FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "__import__", "open", "input",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
    "breakpoint", "exit", "quit",
}


ALLOWED_SCRIPT_IMPORTS = {"math", "Part", "FreeCAD"}


def validate_freecad_script_ast(script: str) -> None:
    """Ensure AI-generated FreeCAD Python script is safe and defines build_model()."""
    try:
        tree = ast.parse(script)
    except SyntaxError as exc:
        raise ValueError(f"Generated FreeCAD script has a syntax error on line {exc.lineno}: {exc.msg}")

    has_build_model = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_SCRIPT_IMPORTS:
                    raise ValueError(
                        f"Import '{alias.name}' is not allowed. Only math, Part, and FreeCAD are allowed."
                    )
        if isinstance(node, ast.ImportFrom):
            if node.module not in ALLOWED_SCRIPT_IMPORTS:
                raise ValueError(
                    f"Import from '{node.module}' is not allowed. Only math, Part, and FreeCAD are allowed."
                )
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise ValueError("global/nonlocal statements are not allowed in FreeCAD scripts.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Access to dunder attribute '{node.attr}' is not allowed.")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"Access to dunder identifier '{node.id}' is not allowed.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            raise ValueError(f"Call to '{node.func.id}' is not allowed in FreeCAD scripts.")
        if isinstance(node, ast.FunctionDef) and node.name == "build_model":
            has_build_model = True
            has_return = any(
                isinstance(sub, ast.Return) and sub.value is not None
                for sub in ast.walk(node)
            )
            if not has_return:
                raise ValueError("build_model() must return a Part.Shape or a dict of named Part.Shape objects.")

    if not has_build_model:
        raise ValueError("FreeCAD script must define a function named 'build_model()' that returns a Part.Shape.")


def resolve_model(requested: Optional[str]) -> str:
    if requested and requested in ALLOWED_MODELS:
        return requested
    return DEFAULT_GEMINI_MODEL if DEFAULT_GEMINI_MODEL in ALLOWED_MODELS else "gemini-3.5-flash-lite"


# ---------- AI PROMPTS ----------
HYBRID_CAD_INSTRUCTION = """
You are a Senior Mechanical CAD Engineer generating exact, manufacturable 3D models in FreeCAD 26.3 (all units in mm).
You MUST output ONLY raw JSON (no Markdown fences, no prose outside JSON).

You support TWO CAD generation modes:
1. "parametric": Best for enclosures, boxes, housings, panels, cylindrical flanges, cups, sensor blocks.
2. "freecad_script": Best for ANY custom or complex 3D mechanical part that is NOT a simple box/cylinder enclosure — e.g. spur/bevel gears, pulleys, L-brackets with gussets, heatsinks with fin arrays, impellers/turbines, pipe elbows/tees/manifolds, ergonomic handles, hinges, clamps, wrenches, knurled knobs, springs, brackets, custom assemblies, lofted/swept parts.

CRITICAL ENGINEERING POLICY — DETAILED INSPECTION FOR EVERY DESIGN:
- NEVER simplify a real product or mechanical part into plain bare boxes or featureless cylinders!
- Before generating geometry, ALWAYS perform a thorough engineering inspection in "design_notes" covering:
  1. Object identity & realistic real-world scale in mm (infer engineering dimensions if unspecified — NEVER reject with "needs_clarification" for normal requests).
  2. Complete category feature checklist (include EVERY applicable mechanical feature):
     * Enclosures / Medical & Electronic Housings: hollow shell (2.5-3.5 mm wall), recessed bezel/screen cutouts, button/LED/port holes, ventilation louver slots, internal PCB standoffs/screw bosses, snap lips/flanges, outer fillets/chamfers.
     * Fluidic / Vessels / Valves / Pipes / Filters / Caps: open hollow bores, flared collars, stepped cylinder retention/thread rings, radial side ports with stepped collars & channels, annular O-ring grooves, domed caps with outer grip ribs, knurled protector caps.
     * Brackets / Mounts / Frames / Hinges: flanges, counterbored/countersunk fastener patterns, triangular gusset ribs, bearing/shaft bores, edge fillets.
     * Precision Hardware (Gears, Pulleys, Impellers, Heatsinks, Knobs): full radial loops of teeth/fins/blades/knurling flutes, stepped hubs, shaft bores/keyways, chamfers.
  3. Multi-Part / Assembly Plan: if multiple separate or mating components exist (or exploded diagram), use Option C (`dict` of separate solids) with 0.25-0.35 mm slip-fit clearances and flat Z=0 print orientation.
- Only return "needs_clarification" if the request is completely meaningless (e.g. "asdf" or "make something").

=== OUTPUT FORMAT ===
Option A — Parametric Mode:
{
  "status": "success",
  "mode": "parametric",
  "design_notes": "DETAILED INSPECTION REPORT: (1) Product & overall mm scale, (2) Every feature inspected & built (walls, cutouts, bosses, ribs, holes, slots, fillets), (3) Fit & printability.",
  "questions": [],
  "design": {
    "mode": "parametric",
    "design_name": "Short_Descriptive_Name",
    "shape": "box" | "cylinder",
    "dimensions": {"length": L, "width": W, "height": H} OR {"radius": R, "height": H},
    "unit": "mm",
    "features": {
      "draft": {"enabled": false, "angle": 1.5, "neutral_face": "front"|"back"|"bottom"|"top"},
      "taper": {"enabled": false, "scale": 0.85, "axis": "x"|"y"|"z"},
      "shell": {"enabled": false, "wall_thickness": 3.0, "open_face": "back"|"front"|"top"|"bottom"|"left"|"right"|"both"|"none"},
      "holes": [{"radius": R, "x": X, "y": Y} or {"radius": R, "x": X, "z": Z}],
      "slots": [{"length": L, "width": W, "x": X, "y": Y}],
      "front_cutouts": [{"face": "front"|"back", "x": X, "z": Z, "width": W, "height": H, "depth": D}],
      "finger_cavity": null or {"enabled": true, "width": W, "height": H},
      "advanced_holes": [{"hole_type": "counterbore"|"countersink"|"threaded", "axis": "x"|"y"|"z", "direction": "+"|"-", "x": X, "y": Y, "z": Z, "radius": R, "depth": D, "cb_radius": R2, "cb_depth": D2, "cs_radius": R2, "cs_angle": 90, "pitch": 0.7, "nominal_radius": null}],
      "patterns": [{"type": "linear"|"circular", "feature": "hole"|"front_cutout"|"slot", "plane": "xy"|"xz", ...}],
      "mirror": {"enabled": false, "planes": ["x"], "include_holes": true, "include_slots": true, "include_cutouts": true, "include_advanced_holes": true, "include_additives": true, "include_extrude": true, "include_cut": true, "include_revolve": false, "include_bosses": true, "include_ribs": true},
      "extrude": [{"profile": "rectangle"|"circle"|"polygon", "operation": "add"|"subtract", "axis": "x"|"y"|"z", "x": X, "y": Y, "z": Z, "depth": D, "width": W, "height": H, "radius": R, "points": [[u,v],...]}],
      "cut": [...],
      "revolve": [{"operation": "add"|"subtract", "axis": "x"|"y"|"z", "x": X, "y": Y, "z": Z, "angle": 360, "profile": [[r,a],...]}],
      "additive_shapes": [{"type": "cylinder"|"cone"|"sphere", "x": X, "y": Y, "z": Z, "radius": R, "radius1": R1, "radius2": R2, "height": H}],
      "bosses": [{"axis": "z"|"y"|"x", "direction": "+"|"-", "x": X, "y": Y, "z": Z, "outer_radius": R_out, "inner_radius": R_in, "height": H, "hole_depth": D}],
      "ribs": [{"axis": "x"|"y", "x": X, "y": Y, "z": Z, "length": L, "width": W, "height": H, "tapered": true}],
      "fillet": {"enabled": false, "radius": 2.0, "target": "outer"|"vertical"|"top"|"bottom"},
      "chamfer": {"enabled": false, "distance": 1.0, "target": "outer"|"vertical"|"top"|"bottom"|"open_rim"}
    }
  }
}

Coordinate rules for Parametric Mode:
- Box spans X:[0, length], Y:[0, width], Z:[0, height]. Front face is Y=0, Back is Y=width, Bottom is Z=0, Top is Z=height.
- Cylinder is centered at X=0, Y=0, Z:[0, height].
- Never enable both draft and taper. Never overlap fillet and chamfer targets.
- Bosses/additives/extrusions MUST overlap or touch the main body (>= 0.1 mm) so the final model is 1 connected solid!

Option B — FreeCAD Script Mode (preferred for single mechanical parts like gears, brackets, heatsinks, pipe fittings, handles):
{
  "status": "success",
  "mode": "freecad_script",
  "design_notes": "DETAILED INSPECTION REPORT: (1) Part & mm scale, (2) Every inspected feature (profiles, bores, ribs, flanges, teeth/knurling, fillets), (3) Structural & boolean plan.",
  "questions": [],
  "design": {
    "mode": "freecad_script",
    "design_name": "Short_Descriptive_Name",
    "unit": "mm",
    "allow_multi_solid": false,
    "script": "def build_model():\n    ...\n    return shape"
  }
}

Option C — Multi-Part 3D-Printable Assembly Kit (USE THIS whenever the user asks for separate parts, an assembly, a kit, multiple components, base+lid, housing+caps, or an exploded view):
{
  "status": "success",
  "mode": "freecad_script",
  "design_notes": "DETAILED INSPECTION REPORT: List every separate component, every sub-feature inspected on each part, mating assembly clearances (0.25-0.35mm), and Z=0 print orientation.",
  "questions": [],
  "design": {
    "mode": "freecad_script",
    "design_name": "Short_Kit_Name",
    "unit": "mm",
    "allow_multi_solid": true,
    "auto_layout": true,
    "part_spacing": 12.0,
    "script": "def build_model():\n    # Build each part cleanly as its own solid\n    housing = ...\n    top_cap = ...\n    bottom_cap = ...\n    return {\n        \"Main_Housing\": housing,\n        \"Top_Cap\": top_cap,\n        \"Bottom_Cap\": bottom_cap\n    }"
  }
}

Strict Rules for Multi-Part Kits (Option C):
- Return a Python `dict` mapping each part's short name to its own valid single solid `Part.Shape`.
- DO NOT fuse separate parts together! The CAD engine automatically places every part flat on Z=0 side-by-side with `part_spacing` mm gap on a single print plate (and exports them as separate named bodies inside `.FCStd` + combined `.STEP`/`.STL`).
- Design realistic 3D-printing assembly tolerances: 0.25 mm radial / 0.30 mm axial clearance on mating spigots, socket lips, screw bosses, or snap rings so the printed parts fit together cleanly!
- Orient each part in its best 3D-printing orientation (flat face down).

Strict Rules for "script" in FreeCAD Script Mode (Options B & C):
1. DO NOT write any unauthorized imports. Pre-loaded globals are: `App`, `FreeCAD`, `Part`, `Vector`, `Matrix`, `Rotation`, `Placement`, `math`, `layout_for_print`.
2. Define `def build_model():` returning ONE valid solid `Part.Shape` (Option B) OR a `dict` of named valid solid `Part.Shape`s (Option C).
3. Inside each individual solid, ensure all fused sub-parts overlap by at least 0.1 mm so that part is 1 connected solid.
4. For boolean cuts, extend the cutter tool 1.0 mm past entry/exit surfaces to avoid coplanar artifacts.
5. For `Part.makePolygon(pts)` -> `Part.Face(wire)`: ALWAYS close the polygon (`pts + [pts[0]]`) and check no duplicate consecutive points.
6. Wrap optional `makeFillet` / `makeChamfer` calls carefully (filtering valid edges and checking radius < min_edge/3, or wrapping non-critical fillets in `try/except` so a tricky edge never breaks the build).
7. Use `removeSplitter()` before returning if appropriate, and ensure every shape has `isValid()` and `Volume > 0`.
"""


def normalize_design_json(design_dict):
    if not isinstance(design_dict, dict):
        raise ValueError("Design must be a JSON object.")
    if design_dict.get("mode") == "freecad_script" or "script" in design_dict:
        design_dict["mode"] = "freecad_script"
        design_dict.setdefault("unit", "mm")
        design_dict.setdefault("design_name", "Custom_CAD_Part")
        design_dict.setdefault("allow_multi_solid", False)
        return design_dict

    design_dict["mode"] = "parametric"
    if design_dict.get("shape") in ("revolve", "extrude", "cut", "fillet", "chamfer", "shell", "draft", "taper"):
        design_dict["shape"] = "box"
        design_dict.setdefault("dimensions", {"length": 100, "width": 80, "height": 20})
    if "shape" not in design_dict:
        for shape_key in ("box", "cylinder"):
            if shape_key in design_dict and isinstance(design_dict[shape_key], dict):
                design_dict["shape"] = shape_key
                design_dict["dimensions"] = design_dict.pop(shape_key)
                break
    if "dimensions" not in design_dict and design_dict.get("shape"):
        if all(k in design_dict for k in ("length", "width", "height")):
            design_dict["dimensions"] = {
                "length": design_dict.pop("length"),
                "width": design_dict.pop("width"),
                "height": design_dict.pop("height"),
            }
        elif all(k in design_dict for k in ("radius", "height")):
            design_dict["dimensions"] = {
                "radius": design_dict.pop("radius"),
                "height": design_dict.pop("height"),
            }
    design_dict.setdefault("unit", "mm")
    design_dict.setdefault("design_name", "AI_CAD_Design")
    if "features" not in design_dict:
        feature_keys = [
            "holes", "slots", "front_cutouts", "additive_shapes",
            "advanced_holes", "patterns", "extrude", "cut", "revolve",
            "draft", "taper", "shell", "fillet", "chamfer", "mirror",
            "finger_cavity", "bosses", "ribs",
        ]
        features = {}
        for key in feature_keys:
            if key in design_dict:
                features[key] = design_dict.pop(key)
        design_dict["features"] = features
    return design_dict


def validate_and_dump_design(raw_design: dict, status_code: int = 422) -> dict:
    design_dict = normalize_design_json(dict(raw_design))
    if design_dict.get("mode") == "freecad_script":
        script_design = ScriptCADDesign.model_validate(design_dict)
        validate_freecad_script_ast(script_design.script)
        return script_design.model_dump()
    param_design = CADDesign.model_validate(design_dict)
    data = param_design.model_dump()
    validate_design_data(data, status_code)
    return data


def _parse_gemini_json(raw_text: str) -> dict:
    """Parse JSON from Gemini output, recovering from fences, surrounding prose, or unescaped control chars."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty response text")

    candidates = []
    text = raw_text.strip()
    candidates.append(text)

    # Strip ```json ... ``` or ``` ... ``` fences
    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    if fenced and fenced not in candidates:
        candidates.append(fenced)

    # Extract fenced block if prose preceded it
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    if m and m.group(1).strip() not in candidates:
        candidates.append(m.group(1).strip())

    # Extract outermost {...} object span
    start_idx = fenced.find("{")
    end_idx = fenced.rfind("}")
    if start_idx != -1 and end_idx > start_idx:
        span = fenced[start_idx : end_idx + 1]
        if span not in candidates:
            candidates.append(span)

    last_err = None
    for cand in candidates:
        for strict_mode in (True, False):
            try:
                parsed = json.loads(cand, strict=strict_mode)
                if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
                    parsed = parsed[0]
                if isinstance(parsed, dict):
                    return parsed
                last_err = ValueError(f"Expected JSON object, got {type(parsed).__name__}")
            except json.JSONDecodeError as exc:
                last_err = exc

    raise ValueError(f"Invalid JSON: {last_err}")


def call_gemini_cad(contents, model_name: str) -> dict:
    if gemini_client is None:
        raise HTTPException(503, "Gemini API key is missing.")
    candidate_models = [model_name] + [m for m in FALLBACK_MODELS if m != model_name]
    last_err = None
    saw_unavailable = False
    saw_invalid_json = False

    for candidate in candidate_models:
        # Allow one retry on the primary model if it outputs malformed/truncated JSON
        max_json_attempts = 2 if candidate == model_name else 1
        for attempt in range(max_json_attempts):
            try:
                response = gemini_client.models.generate_content(
                    model=candidate,
                    contents=contents,
                    config={
                        "response_mime_type": "application/json",
                        "max_output_tokens": 8192,
                    },
                )
            except Exception as gemini_error:
                last_err = str(gemini_error)
                is_fallbackable = any(
                    code in last_err.upper()
                    for code in (
                        "500", "502", "503", "504", "UNAVAILABLE", "INTERNAL", "BAD_GATEWAY",
                        "429", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND",
                        "TIMEOUT", "TIMED OUT", "DEADLINE",
                        "10054", "CONNECTION", "RESET", "CLOSED", "ABORTED", "DISCONNECTED",
                    )
                )
                if is_fallbackable:
                    saw_unavailable = True
                    break
                raise HTTPException(502, "Gemini call failed: " + last_err)

            raw_text = getattr(response, "text", None) if response else None
            if not raw_text or not raw_text.strip():
                last_err = f"{candidate}: empty response"
                saw_invalid_json = True
                continue

            try:
                return _parse_gemini_json(raw_text)
            except ValueError as parse_err:
                last_err = f"{candidate}: {parse_err}"
                saw_invalid_json = True
                continue

    if saw_invalid_json and not saw_unavailable:
        raise HTTPException(502, "Gemini returned invalid JSON after retries. Please try again or add a short note in the prompt box.")
    if saw_unavailable and not saw_invalid_json:
        raise HTTPException(503, "All Gemini models are currently busy or unavailable: " + (last_err or "unknown error"))
    raise HTTPException(502, "Gemini could not produce valid CAD JSON: " + (last_err or "unknown error"))


# ---------- FREECAD RUNNER ----------
def read_status_file():
    if not os.path.isfile(STATUS_FILE):
        return None
    try:
        with open(STATUS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _run_freecad_once(cad_data: dict) -> dict:
    with cad_lock:
        macro_to_use = MACRO_FILE if os.path.isfile(MACRO_FILE) else FALLBACK_MACRO_FILE
        if not os.path.isfile(macro_to_use):
            raise HTTPException(500, f"FreeCAD generator macro not found at {macro_to_use}")

        os.makedirs(CAD_FOLDER, exist_ok=True)
        os.makedirs(OUTPUT_FOLDER, exist_ok=True)

        payload = dict(cad_data)
        safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", str(payload.get("design_name", "CAD_Model"))).strip("_") or "CAD_Model"
        unique_name = f"{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        payload["design_name"] = unique_name

        if os.path.isfile(STATUS_FILE):
            try:
                os.remove(STATUS_FILE)
            except OSError:
                pass

        with open(JSON_FILE, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

        expected_files = {
            "FCStd": os.path.join(OUTPUT_FOLDER, unique_name + ".FCStd"),
            "STEP": os.path.join(OUTPUT_FOLDER, unique_name + ".step"),
            "STL": os.path.join(OUTPUT_FOLDER, unique_name + ".stl"),
        }

        env = os.environ.copy()
        env["CAD_BASE_FOLDER"] = CAD_FOLDER
        env["CAD_INPUT_FILE"] = JSON_FILE
        env["CAD_OUTPUT_FOLDER"] = OUTPUT_FOLDER
        env["CAD_STATUS_FILE"] = STATUS_FILE

        # Prefer headless freecadcmd (fast, no GUI popup)
        fc_cmd_resolved = FREECAD_CMD if os.path.isfile(FREECAD_CMD) else shutil.which(FREECAD_CMD)
        if fc_cmd_resolved:
            try:
                proc = subprocess.run(
                    [fc_cmd_resolved, macro_to_use],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
            except subprocess.TimeoutExpired:
                raise HTTPException(504, "Headless FreeCAD generation timed out after 120s.")
            except Exception as error:
                raise HTTPException(500, "Could not run FreeCADCmd: " + str(error))

            st = read_status_file()
            if st and st.get("status") == "error":
                raise HTTPException(422, "FreeCAD Error: " + st.get("error", "Unknown CAD error"))
            if proc.returncode != 0 and not all(os.path.isfile(p) and os.path.getsize(p) > 0 for p in expected_files.values()):
                err_tail = (proc.stderr or proc.stdout or "").strip()[-600:]
                raise HTTPException(422, f"FreeCAD exited with code {proc.returncode}: {err_tail}")
        else:
            if not os.path.isfile(FREECAD_EXE):
                raise HTTPException(500, "Neither FreeCADCmd nor FreeCAD executable was found.")
            try:
                process = subprocess.Popen([FREECAD_EXE, macro_to_use], env=env)
            except Exception as error:
                raise HTTPException(500, "Could not launch FreeCAD: " + str(error))

            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                st = read_status_file()
                if st and st.get("design_name") == unique_name and st.get("status") == "error":
                    raise HTTPException(422, "FreeCAD Error: " + st.get("error", "Unknown CAD error"))
                if all(os.path.isfile(p) and os.path.getsize(p) > 0 for p in expected_files.values()):
                    break
                if process.poll() is not None:
                    st = read_status_file()
                    if st and st.get("status") == "error":
                        raise HTTPException(422, "FreeCAD Error: " + st.get("error", "Unknown CAD error"))
                    raise HTTPException(500, "FreeCAD closed before all CAD files were generated.")
                time.sleep(0.4)

        if not all(os.path.isfile(p) and os.path.getsize(p) > 0 for p in expected_files.values()):
            st = read_status_file()
            err_msg = st.get("error") if st else "FreeCAD did not produce all 3 output files (.FCStd, .step, .stl)."
            raise HTTPException(422, err_msg)

        st = read_status_file() or {}
        return {
            "status": "success",
            "message": "All 3 CAD files (.FCStd, .step, .stl) generated in Output Folder",
            "design_name": unique_name,
            "mode": payload.get("mode", "parametric"),
            "shape": payload.get("shape", "custom"),
            "dimensions": payload.get("dimensions"),
            "output_folder": OUTPUT_FOLDER,
            "files": expected_files,
            "download_urls": {
                "FCStd": f"/files/{unique_name}.FCStd",
                "STEP": f"/files/{unique_name}.step",
                "STL": f"/files/{unique_name}.stl",
            },
            "zip_url": f"/outputs/{unique_name}/zip",
            "preview_url": f"/models/{unique_name}.stl",
            "metrics": st.get("metrics"),
        }


SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_TEXT_EXTS = {".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".svg"}


def _extract_docx_text(file_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
        if "word/document.xml" not in zf.namelist():
            raise HTTPException(400, "Invalid .docx document (missing word/document.xml).")
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs = []
    for para in root.iter():
        if para.tag.endswith("}p"):
            runs = [node.text for node in para.iter() if node.tag.endswith("}t") and node.text]
            if runs:
                paragraphs.append("".join(runs))
    text = "\n".join(paragraphs).strip()
    if not text:
        raise HTTPException(400, "The uploaded .docx file appears to contain no readable text.")
    return text[:60000]


def _extract_dxf_summary(file_bytes: bytes) -> str:
    if file_bytes.startswith(b"AutoCAD Binary DXF"):
        raise HTTPException(400, "Binary DXF is not supported. Please save/export the drawing as ASCII DXF.")
    raw = file_bytes.decode("utf-8", errors="replace")
    lines = raw.splitlines()
    if len(lines) < 4:
        raise HTTPException(400, "Invalid or empty DXF file.")

    pairs = []
    i = 0
    n = len(lines)
    while i + 1 < n:
        pairs.append((lines[i].strip(), lines[i + 1].strip()))
        i += 2

    unit_map = {"0": "unitless", "1": "inches", "2": "feet", "4": "mm", "5": "cm", "6": "m"}
    insunits = "unknown"
    section = None
    cur_var = None
    in_entities = False
    cur_ent = None
    polyline_active = None

    circles, arcs, lwpolys, lines_ent, texts = [], [], [], [], []
    layers = set()
    xs, ys = [], []

    def _f(v, default=0.0):
        try:
            return float(v)
        except Exception:
            return default

    def _flush_entity(ent):
        if not ent:
            return
        etype = ent["type"]
        layer = ent.get("layer", "0")
        layers.add(layer)
        if etype == "LINE":
            x1, y1 = _f(ent.get("10")), _f(ent.get("20"))
            x2, y2 = _f(ent.get("11")), _f(ent.get("21"))
            xs.extend([x1, x2]); ys.extend([y1, y2])
            lines_ent.append((layer, round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)))
        elif etype == "CIRCLE":
            cx, cy, r = _f(ent.get("10")), _f(ent.get("20")), _f(ent.get("40"))
            xs.extend([cx - r, cx + r]); ys.extend([cy - r, cy + r])
            circles.append((layer, round(cx, 3), round(cy, 3), round(r, 3)))
        elif etype == "ARC":
            cx, cy, r = _f(ent.get("10")), _f(ent.get("20")), _f(ent.get("40"))
            a0, a1 = _f(ent.get("50")), _f(ent.get("51"))
            xs.extend([cx - r, cx + r]); ys.extend([cy - r, cy + r])
            arcs.append((layer, round(cx, 3), round(cy, 3), round(r, 3), round(a0, 2), round(a1, 2)))
        elif etype == "LWPOLYLINE":
            pts = ent.get("pts", [])
            if pts:
                for px, py in pts:
                    xs.append(px); ys.append(py)
                closed = bool(int(_f(ent.get("70", 0))) & 1)
                lwpolys.append((layer, closed, [(round(px, 3), round(py, 3)) for px, py in pts]))
        elif etype in ("TEXT", "MTEXT"):
            txt = (ent.get("text", "") or "").replace("\\P", " ").strip()
            if txt:
                texts.append((layer, round(_f(ent.get("10")), 3), round(_f(ent.get("20")), 3), txt))

    idx = 0
    while idx < len(pairs):
        code, val = pairs[idx]
        idx += 1
        if code == "0" and val == "SECTION":
            if idx < len(pairs) and pairs[idx][0] == "2":
                section = pairs[idx][1].upper()
                in_entities = (section == "ENTITIES")
                idx += 1
            continue
        if code == "0" and val == "ENDSEC":
            _flush_entity(cur_ent)
            cur_ent = None
            if polyline_active and polyline_active.get("pts"):
                lwpolys.append((polyline_active["layer"], polyline_active["closed"], polyline_active["pts"]))
            polyline_active = None
            section = None
            in_entities = False
            continue

        if section == "HEADER":
            if code == "9":
                cur_var = val
            elif cur_var == "$INSUNITS" and code == "70":
                insunits = unit_map.get(val, val)
            continue

        if not in_entities:
            continue

        if code == "0":
            _flush_entity(cur_ent)
            cur_ent = None
            if val == "POLYLINE":
                polyline_active = {"layer": "0", "closed": False, "pts": [], "in_header": True}
            elif val == "VERTEX" and polyline_active is not None:
                polyline_active["in_header"] = False
                cur_ent = {"type": "POLY_VERTEX"}
            elif val == "SEQEND" and polyline_active is not None:
                if polyline_active["pts"]:
                    lwpolys.append((polyline_active["layer"], polyline_active["closed"], polyline_active["pts"]))
                polyline_active = None
            else:
                cur_ent = {"type": val.upper(), "pts": [], "text": ""}
            continue

        if polyline_active is not None and polyline_active["in_header"]:
            if code == "8":
                polyline_active["layer"] = val
            elif code == "70":
                polyline_active["closed"] = bool(int(_f(val, 0)) & 1)
            continue

        if cur_ent is None:
            continue

        if cur_ent["type"] == "POLY_VERTEX" and polyline_active is not None:
            if code == "10":
                cur_ent["_x"] = _f(val)
            elif code == "20":
                x_v = cur_ent.get("_x", 0.0)
                y_v = _f(val)
                xs.append(x_v); ys.append(y_v)
                polyline_active["pts"].append((round(x_v, 3), round(y_v, 3)))
            continue

        if code == "8":
            cur_ent["layer"] = val
        elif cur_ent["type"] == "LWPOLYLINE":
            if code == "10":
                cur_ent["_px"] = _f(val)
            elif code == "20":
                cur_ent["pts"].append((cur_ent.get("_px", 0.0), _f(val)))
            else:
                cur_ent[code] = val
        elif cur_ent["type"] in ("TEXT", "MTEXT") and code in ("1", "3"):
            cur_ent["text"] = cur_ent.get("text", "") + val
        else:
            cur_ent[code] = val

    if not (circles or arcs or lwpolys or lines_ent or texts):
        raise HTTPException(400, "No readable 2D geometry entities found in this DXF file.")

    out = [f"DXF Units ($INSUNITS): {insunits}", f"Layers: {', '.join(sorted(layers)) or '0'}"]
    if xs and ys:
        xmin, xmax = round(min(xs), 3), round(max(xs), 3)
        ymin, ymax = round(min(ys), 3), round(max(ys), 3)
        out.append(
            f"Overall 2D Bounding Box: X=[{xmin}, {xmax}] (width={round(xmax - xmin, 3)}), "
            f"Y=[{ymin}, {ymax}] (height={round(ymax - ymin, 3)})"
        )
    if lwpolys:
        out.append(f"\nPolylines ({len(lwpolys)}):")
        for idx_p, (lay, closed, pts) in enumerate(lwpolys[:40], 1):
            pts_str = ", ".join(f"[{p[0]}, {p[1]}]" for p in pts[:60])
            suffix = " ..." if len(pts) > 60 else ""
            out.append(f"  {idx_p}. layer={lay}, closed={closed}, vertices=[{pts_str}{suffix}]")
    if circles:
        out.append(f"\nCircles ({len(circles)}):")
        for idx_c, (lay, cx, cy, r) in enumerate(circles[:100], 1):
            out.append(f"  {idx_c}. layer={lay}, center=({cx}, {cy}), radius={r}, diameter={round(2*r, 3)}")
    if arcs:
        out.append(f"\nArcs ({len(arcs)}):")
        for idx_a, (lay, cx, cy, r, a0, a1) in enumerate(arcs[:60], 1):
            out.append(f"  {idx_a}. layer={lay}, center=({cx}, {cy}), radius={r}, angles=({a0}..{a1} deg)")
    if lines_ent:
        out.append(f"\nLines ({len(lines_ent)}):")
        for idx_l, (lay, x1, y1, x2, y2) in enumerate(lines_ent[:120], 1):
            out.append(f"  {idx_l}. layer={lay}, ({x1}, {y1}) -> ({x2}, {y2})")
    if texts:
        out.append(f"\nText / Dimension Callouts ({len(texts)}):")
        for idx_t, (lay, tx, ty, txt) in enumerate(texts[:80], 1):
            out.append(f"  {idx_t}. [{lay} @ ({tx}, {ty})]: {txt}")

    return "\n".join(out)[:60000]


def extract_uploaded_attachment(filename: str, content_type: str, file_bytes: bytes):
    if not file_bytes:
        raise HTTPException(400, "Uploaded file is empty.")
    if len(file_bytes) > 20_000_000:
        raise HTTPException(400, "File too large. Maximum 20 MB.")

    safe_name = os.path.basename(filename or "attachment")
    ext = os.path.splitext(safe_name)[1].lower()
    ctype = (content_type or "").split(";")[0].strip().lower()

    if ext in SUPPORTED_IMAGE_EXTS or ctype.startswith("image/"):
        mime = ctype if ctype.startswith("image/") else f"image/{ext.lstrip('.') or 'png'}"
        if mime == "image/jpg":
            mime = "image/jpeg"
        return safe_name, file_bytes, mime, None

    if ext == ".pdf" or ctype == "application/pdf":
        return safe_name, file_bytes, "application/pdf", None

    if ext == ".dxf" or ctype in ("application/dxf", "image/vnd.dxf", "image/x-dxf"):
        return safe_name, None, None, _extract_dxf_summary(file_bytes)

    if ext == ".docx" or ctype == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return safe_name, None, None, _extract_docx_text(file_bytes)

    if ext in SUPPORTED_TEXT_EXTS or ctype.startswith("text/") or ctype in ("application/json",):
        text = file_bytes.decode("utf-8", errors="replace").strip()
        if not text:
            raise HTTPException(400, "Uploaded text document is empty.")
        return safe_name, None, None, text[:60000]

    raise HTTPException(
        400,
        "Unsupported file type. Upload an image (PNG, JPG, WebP), CAD drawing (DXF), or document (PDF, DOCX, TXT, MD, CSV, JSON).",
    )


UNIVERSAL_CAD_GEOMETRY_RULES = """
=== MANDATORY GEOMETRY & BOOLEAN CONSTRUCTION RULES (ALL DESIGNS) ===
When building any 3D CAD model (from text prompts, images, DXFs, or specs), DO NOT oversimplify it into bare blocks or featureless cylinders!
1. BOOLEAN ORDER & CUTTER RULES (CRITICAL — NEVER PLUG OR SLICE A PART!):
   - ALWAYS fuse ALL exterior features FIRST while solid (outer shells, flared cones, collars, thread rings, ribs, gussets, bosses, nozzles, teeth/fins, and side ports)!
   - Cut ALL interior bores, socket cavities, recesses, and port channels LAST (extending cutters >= 2 mm past faces) so internal passages stay 100% open!
   - EXTERNAL GROOVES: NEVER cut a solid makeCylinder(R, ...) to make an outside groove (that slices the part into floating pieces!). Always use an annular ring cutter: makeCylinder(R_out + 2, h, ...).cut(makeCylinder(R_out - depth, h + 2, ...)).
   - CAPS / DOMES WITH NOZZLES: First build a straight cylindrical skirt (radius R_cap, height H_skirt >= 12 mm), fuse a cone/dome overlapping >= 2 mm in Z, fuse nozzles/ribs overlapping >= 1.5 mm, and cut the inner socket ONLY inside the straight skirt (r_socket <= R_cap - 2.5, h_socket <= H_skirt - 1.5) so it NEVER breaches the taper!
   - SIDE PORTS / BRANCHES: Overlap >= 3 mm deep into the main wall (start port cylinders from centerline or r_in, NOT at r_out).
   - CLAMP SLITS / FLEX SLOTS: Cut a clamping slit on ONE radial side only (e.g. X=[0..R_out+1]), NEVER across the full diameter (-R_out..+R_out), or it slices the ring in half!
   - Every named part in a Multi-Part dict MUST remain 1 single connected solid (len(Solids) == 1).
2. PART ORIENTATION FOR 3D PRINTING:
   - Build caps, rings, flanges, gears, brackets, and O-rings upright along +Z (Vector(0,0,1)) with their flat/open base at Z=0 so they sit flat on the print bed.
   - Match port directions and ratios visible in any image (e.g., if side ports point in the same direction, align them identically).
3. UNIVERSAL FEATURE FIDELITY:
   - Threaded / ribbed necks: NEVER use Part.makeTorus for thread/collar rings on a body (torus tangent lines fail to fuse!). Fuse solid Part.makeCylinder(R_neck + 1.2, 1.5, ...) rings BEFORE cutting bores. Use Part.makeTorus ONLY for standalone O-rings!
   - Caps / Knobs / Grips: Add radial arrays (`for i in range(N):`) of outer grip ribs, lugs, or knurling flutes — NEVER return a featureless puck when ribs/knurling are appropriate!
   - Enclosures / Cases: Include realistic wall thickness (2.5-3.5 mm), screen/display recesses, button/connector cutouts, vent slots, internal mounting standoffs/bosses, and outer edge fillets.
"""


def build_prompt_contents(
    prompt: str,
    current_design: Optional[dict],
    force_mode: str,
    binary_parts: Optional[list[tuple[str, bytes, str]]] = None,
    doc_sections: Optional[list[tuple[str, str]]] = None,
):
    mode_hint = ""
    if force_mode == "parametric":
        mode_hint = "\nMODE REQUIREMENT: You MUST return mode='parametric' JSON.\n"
    elif force_mode == "freecad_script":
        mode_hint = "\nMODE REQUIREMENT: You MUST return mode='freecad_script' JSON with build_model().\n"
    elif force_mode == "multi_part":
        mode_hint = (
            "\nMODE REQUIREMENT: You MUST return Option C (Multi-Part 3D-Printable Kit): "
            "mode='freecad_script', allow_multi_solid=true, auto_layout=true, and build_model() returning a dict of separate named Part.Shape objects with 0.25mm mating assembly clearances.\n"
        )

    edit_ctx = ""
    if current_design:
        edit_ctx = (
            "\nCURRENT EXISTING DESIGN (modify/extend this design according to the user's request while keeping existing features unless asked to remove/change them):\n"
            + json.dumps(current_design, indent=2)
            + "\n"
        )

    doc_ctx = ""
    if doc_sections:
        blocks = []
        for idx, (fname, dtext) in enumerate(doc_sections, start=1):
            blocks.append(
                f"\nATTACHED ENGINEERING DOCUMENT {idx} ({fname}):\n"
                f"--- BEGIN DOCUMENT {idx} ---\n{dtext}\n--- END DOCUMENT {idx} ---\n"
            )
        doc_ctx = "".join(blocks)

    attach_note = (
        "\nATTACHMENT INSPECTION REQUIREMENT: Inspect EVERY visible feature, count, proportion, port, rib, cutout, and labeled sub-part in the attached files and list them in design_notes before coding.\n"
        if (binary_parts or doc_sections)
        else ""
    )
    text_prompt = f"{HYBRID_CAD_INSTRUCTION}{UNIVERSAL_CAD_GEOMETRY_RULES}{attach_note}{mode_hint}{edit_ctx}{doc_ctx}\nUSER REQUEST:\n{prompt}"
    if binary_parts:
        parts = [genai_types.Part.from_text(text=text_prompt)]
        for _, fbytes, fmime in binary_parts:
            parts.append(genai_types.Part.from_bytes(data=fbytes, mime_type=fmime or "image/png"))
        return parts
    return text_prompt


def run_ai_cad_with_repair(contents, model_name: str, auto_generate: bool = True) -> dict:
    result = call_gemini_cad(contents, model_name)
    if result.get("status") == "needs_clarification":
        questions = result.get("questions") or ["Please provide a few more details about the part you want."]
        return {"status": "needs_clarification", "questions": questions, "design": None}

    if result.get("status") != "success" or not isinstance(result.get("design"), dict):
        raise HTTPException(502, "Gemini response did not match expected CAD JSON format.")

    design_notes = result.get("design_notes", "")
    raw_design = result["design"]
    repair_log = []

    max_repairs = 2 if auto_generate else 1
    last_error = ""
    validated_design = None

    for attempt in range(max_repairs + 1):
        try:
            validated_design = validate_and_dump_design(raw_design, 422)
            if not auto_generate:
                return {
                    "status": "success",
                    "message": "Design interpreted and validated.",
                    "design_notes": design_notes,
                    "questions": [],
                    "design": validated_design,
                    "repair_log": repair_log,
                }
            cad_result = _run_freecad_once(validated_design)
            cad_result["design"] = validated_design
            cad_result["design_notes"] = design_notes
            cad_result["repair_log"] = repair_log
            return cad_result
        except HTTPException as exc:
            last_error = str(exc.detail)
        except Exception as exc:
            last_error = str(exc)

        if attempt >= max_repairs:
            raise HTTPException(422, f"CAD build failed after {attempt + 1} attempt(s): {last_error}")

        repair_log.append(f"Attempt {attempt + 1} error: {last_error}")
        repair_prompt = (
            f"{HYBRID_CAD_INSTRUCTION}\n"
            f"The previous CAD design failed validation/FreeCAD execution with this exact error:\n"
            f"ERROR: {last_error}\n\n"
            f"PREVIOUS DESIGN JSON:\n{json.dumps(raw_design, indent=2)}\n\n"
            f"Fix the geometry, coordinates, fillet/chamfer clearances, or FreeCAD script so each part builds cleanly as a single valid solid in mm. "
            f"(Tip: if a cap/cone split into 2 solids, use a straight cylindrical skirt beneath the cone and keep socket cutter radius <= skirt_r - 2.5 and height <= skirt_h - 1.5; if a clamp/coupler split in half, cut the slit on ONE radial side [0..R+1] only instead of full diameter [-R..+R]; overlap fused bosses/collars >= 2mm.) "
            f"Do NOT drop existing visual details (keep side ports, stepped collars, grip ribs, knurling flutes, nozzles, and hollow bores). Return ONLY raw JSON."
        )
        repaired = call_gemini_cad(repair_prompt, model_name)
        if repaired.get("status") != "success" or not isinstance(repaired.get("design"), dict):
            raise HTTPException(422, f"Auto-repair failed. Original error: {last_error}")
        raw_design = repaired["design"]
        if repaired.get("design_notes"):
            design_notes = repaired["design_notes"]

    raise HTTPException(500, "Unexpected CAD generation failure.")


# ---------- ROUTES ----------
def _serve_studio_html():
    html_sub = os.path.join(BASE_DIR, "frontend", "index_gemini.html")
    html_flat = os.path.join(BASE_DIR, "index_gemini.html")
    html_path = html_sub if os.path.isfile(html_sub) else html_flat
    if not os.path.isfile(html_path):
        raise HTTPException(404, "index_gemini.html not found")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/", dependencies=[Depends(require_auth)])
def root_app():
    return _serve_studio_html()


@app.get("/api")
def home():
    return {
        "message": "AI CAD Studio Pro Backend is running",
        "status": "success",
        "tunnel_mode": TUNNEL_MODE,
        "public_mode": PUBLIC_MODE,
        "output_folder": OUTPUT_FOLDER,
    }


@app.get("/health")
def health():
    fc_cmd_ok = os.path.isfile(FREECAD_CMD) or bool(shutil.which(FREECAD_CMD))
    return {
        "status": "healthy",
        "tunnel_mode": TUNNEL_MODE,
        "public_mode": PUBLIC_MODE,
        "allow_delete": ALLOW_DELETE,
        "output_folder": OUTPUT_FOLDER,
        "freecad_cmd_found": fc_cmd_ok,
        "freecad_exe_found": os.path.isfile(FREECAD_EXE) or bool(shutil.which(FREECAD_EXE)),
        "macro_found": os.path.isfile(MACRO_FILE),
        "gemini_configured": gemini_client is not None,
        "default_model": DEFAULT_GEMINI_MODEL,
        "available_models": ALLOWED_MODELS,
    }


def _find_icon_path(filename: str) -> Optional[str]:
    sub = os.path.join(BASE_DIR, "frontend", filename)
    flat = os.path.join(BASE_DIR, filename)
    if os.path.isfile(sub):
        return sub
    if os.path.isfile(flat):
        return flat
    return None


@app.get("/manifest.webmanifest")
def pwa_manifest():
    icons = []
    if _find_icon_path("app_icon_192.png"):
        icons.append({"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"})
    if _find_icon_path("app_icon_512.png"):
        icons.append({"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"})
    icons.append({"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any"})
    manifest = {
        "name": "PULSE AI CAD Studio Pro",
        "short_name": "PULSE CAD",
        "description": "PULSE Prompt, Image & Document-to-3D CAD Generator exporting FCStd, STEP, and STL.",
        "start_url": "/app",
        "display": "standalone",
        "background_color": "#0b1120",
        "theme_color": "#00205b",
        "icons": icons,
    }
    return JSONResponse(manifest, media_type="application/manifest+json")


@app.get("/icon-192.png")
def pwa_icon_192():
    path = _find_icon_path("app_icon_192.png")
    if not path:
        raise HTTPException(404, "app_icon_192.png not found")
    return FileResponse(path, media_type="image/png")


@app.get("/icon-512.png")
def pwa_icon_512():
    path = _find_icon_path("app_icon_512.png")
    if not path:
        raise HTTPException(404, "app_icon_512.png not found")
    return FileResponse(path, media_type="image/png")


@app.get("/icon.svg")
def pwa_icon():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">'
        '<rect width="128" height="128" rx="26" fill="#ffffff"/>'
        '<rect x="6" y="6" width="116" height="116" rx="22" fill="none" stroke="#00205b" stroke-width="4"/>'
        '<polygon points="64,20 100,40 100,82 64,104 28,82 28,40" fill="none" stroke="#00205b" stroke-width="5" stroke-linejoin="round"/>'
        '<polyline points="20,64 42,64 50,46 58,82 66,38 74,78 82,56 88,64 108,64" fill="none" stroke="#ff6b00" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/sw.js")
def pwa_sw():
    js = (
        "self.addEventListener('install', () => self.skipWaiting());\n"
        "self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));\n"
        "self.addEventListener('fetch', () => {});\n"
    )
    return Response(content=js, media_type="application/javascript")


@app.get("/app", dependencies=[Depends(require_auth)])
def serve_app():
    return _serve_studio_html()


@app.post("/prompt-to-cad", dependencies=[Depends(require_auth), Depends(check_rate_limit)])
def prompt_to_cad(request: DesignPrompt):
    model_name = resolve_model(request.model)
    contents = build_prompt_contents(
        request.prompt,
        request.current_design,
        request.force_mode or "auto",
    )
    return run_ai_cad_with_repair(contents, model_name, auto_generate=True)


async def _handle_files_cad(
    uploaded_files: list[UploadFile],
    prompt: str,
    model: Optional[str],
    force_mode: str,
    current_design_json: Optional[str],
    auto_generate: bool,
):
    if not uploaded_files:
        raise HTTPException(400, "Please upload at least one image or document.")
    if len(uploaded_files) > 10:
        raise HTTPException(400, "Maximum 10 attachments allowed per request.")

    binary_parts: list[tuple[str, bytes, str]] = []
    doc_sections: list[tuple[str, str]] = []
    total_bytes = 0
    names_list = []

    for uf in uploaded_files:
        fbytes = await uf.read()
        total_bytes += len(fbytes)
        if total_bytes > 50_000_000:
            raise HTTPException(400, "Total combined attachment size exceeds 50 MB.")
        safe_name, attach_bytes, attach_mime, doc_text = extract_uploaded_attachment(
            uf.filename or "attachment",
            uf.content_type or "",
            fbytes,
        )
        names_list.append(safe_name)
        if attach_bytes is not None and attach_mime:
            binary_parts.append((safe_name, attach_bytes, attach_mime))
        if doc_text:
            doc_sections.append((safe_name, doc_text))

    current_design = None
    if current_design_json and current_design_json.strip():
        try:
            current_design = json.loads(current_design_json)
        except json.JSONDecodeError:
            current_design = None

    joined_names = ", ".join(names_list)
    default_msg = (
        f"Analyze all attached files ({joined_names}) in full mechanical detail and generate an accurate, high-detail 3D CAD model in mm. "
        "Estimate realistic engineering dimensions if exact numbers are not written in the image. "
        "Reconstruct ALL visible features (side ports, collars, ribs, flanges, domed/tapered caps, knurling, hollow bores). "
        "If the image shows an exploded diagram or multiple labeled components (e.g. 01, 02, 03...), "
        "use Option C (mode='freecad_script', allow_multi_solid=true, auto_layout=true) so build_model() returns a Python dict mapping each unique component name to its separate printable Part.Shape."
    )
    user_text = prompt.strip() or default_msg
    contents = build_prompt_contents(
        user_text,
        current_design,
        force_mode,
        binary_parts=binary_parts,
        doc_sections=doc_sections,
    )
    return run_ai_cad_with_repair(
        contents,
        resolve_model(model),
        auto_generate=auto_generate,
    )


@app.post("/prompt-file-to-cad", dependencies=[Depends(require_auth), Depends(check_rate_limit)])
@app.post("/prompt-image-to-cad", dependencies=[Depends(require_auth), Depends(check_rate_limit)])
async def prompt_image_to_cad(
    files: list[UploadFile] = File(default=[]),
    file: Optional[UploadFile] = File(default=None),
    prompt: str = Form(default=""),
    model: Optional[str] = Form(default=None),
    force_mode: str = Form(default="auto"),
    current_design_json: Optional[str] = Form(default=None),
):
    combined = list(files or [])
    if file is not None:
        combined.append(file)
    return await _handle_files_cad(combined, prompt, model, force_mode, current_design_json, auto_generate=True)


@app.post("/interpret-design", dependencies=[Depends(require_auth), Depends(check_rate_limit)])
def interpret_design(request: DesignPrompt):
    model_name = resolve_model(request.model)
    contents = build_prompt_contents(
        request.prompt,
        request.current_design,
        request.force_mode or "auto",
    )
    return run_ai_cad_with_repair(contents, model_name, auto_generate=False)


@app.post("/interpret-file", dependencies=[Depends(require_auth), Depends(check_rate_limit)])
@app.post("/interpret-image", dependencies=[Depends(require_auth), Depends(check_rate_limit)])
async def interpret_image(
    files: list[UploadFile] = File(default=[]),
    file: Optional[UploadFile] = File(default=None),
    prompt: str = Form(default=""),
    model: Optional[str] = Form(default=None),
):
    combined = list(files or [])
    if file is not None:
        combined.append(file)
    return await _handle_files_cad(combined, prompt, model, "auto", None, auto_generate=False)


@app.post("/generate-cad", dependencies=[Depends(require_auth), Depends(check_rate_limit)])
def generate_cad_endpoint(design: dict):
    validated = validate_and_dump_design(design, 400)
    res = _run_freecad_once(validated)
    res["design"] = validated
    return res


@app.post("/create-box", dependencies=[Depends(require_auth)])
def create_box(design: BoxDesign):
    cad_data = CADDesign(
        design_name=design.design_name,
        shape="box",
        dimensions={"length": design.length, "width": design.width, "height": design.height},
    ).model_dump()
    return _run_freecad_once(cad_data)


@app.get("/outputs", dependencies=[Depends(require_auth)])
def list_outputs():
    if not os.path.isdir(OUTPUT_FOLDER):
        return {"output_folder": OUTPUT_FOLDER, "items": []}

    grouped = {}
    for entry in os.scandir(OUTPUT_FOLDER):
        if not entry.is_file():
            continue
        stem, ext = os.path.splitext(entry.name)
        ext_l = ext.lower()
        if ext_l not in (".fcstd", ".step", ".stl"):
            continue
        stat = entry.stat()
        item = grouped.setdefault(
            stem,
            {
                "design_name": stem,
                "updated_at": stat.st_mtime,
                "formats": {},
                "download_urls": {},
                "preview_url": None,
                "zip_url": f"/outputs/{stem}/zip",
            },
        )
        item["updated_at"] = max(item["updated_at"], stat.st_mtime)
        fmt_key = "FCStd" if ext_l == ".fcstd" else ("STEP" if ext_l == ".step" else "STL")
        item["formats"][fmt_key] = {"filename": entry.name, "size_bytes": stat.st_size}
        item["download_urls"][fmt_key] = f"/files/{entry.name}"
        if fmt_key == "STL":
            item["preview_url"] = f"/models/{entry.name}"

    items = sorted(grouped.values(), key=lambda x: x["updated_at"], reverse=True)
    for it in items:
        it["updated_iso"] = datetime.fromtimestamp(it["updated_at"]).strftime("%Y-%m-%d %H:%M:%S")
        it["has_all_3"] = all(k in it["formats"] for k in ("FCStd", "STEP", "STL"))

    return {"output_folder": OUTPUT_FOLDER, "items": items}


@app.get("/outputs/{design_name}/zip", dependencies=[Depends(require_auth)])
def download_output_zip(design_name: str):
    if os.path.basename(design_name) != design_name or not re.match(r"^[A-Za-z0-9_.-]+$", design_name):
        raise HTTPException(400, "Invalid design name")

    output_real = os.path.realpath(OUTPUT_FOLDER)
    exts = [".FCStd", ".step", ".stl"]
    found_paths = []
    for ext in exts:
        p = os.path.realpath(os.path.join(OUTPUT_FOLDER, design_name + ext))
        if os.path.commonpath([output_real, p]) == output_real and os.path.isfile(p):
            found_paths.append((design_name + ext, p))

    if not found_paths:
        raise HTTPException(404, "No CAD files found for this design")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for arcname, full_path in found_paths:
            zf.write(full_path, arcname=arcname)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{design_name}.zip"'},
    )


@app.delete("/outputs/{design_name}", dependencies=[Depends(require_auth)])
def delete_output_design(design_name: str):
    if not ALLOW_DELETE:
        raise HTTPException(403, "Deleting saved outputs is disabled in public mode.")
    if os.path.basename(design_name) != design_name or not re.match(r"^[A-Za-z0-9_.-]+$", design_name):
        raise HTTPException(400, "Invalid design name")
    output_real = os.path.realpath(OUTPUT_FOLDER)
    deleted = []
    for ext in (".FCStd", ".step", ".stl"):
        p = os.path.realpath(os.path.join(OUTPUT_FOLDER, design_name + ext))
        if os.path.commonpath([output_real, p]) == output_real and os.path.isfile(p):
            os.remove(p)
            deleted.append(design_name + ext)
    if not deleted:
        raise HTTPException(404, "Design files not found")
    return {"status": "deleted", "deleted_files": deleted}


@app.get("/models/{filename}", dependencies=[Depends(require_auth)])
def get_stl_model(filename: str):
    if not filename.lower().endswith(".stl") or os.path.basename(filename) != filename:
        raise HTTPException(400, "Invalid STL filename")
    file_path = os.path.realpath(os.path.join(OUTPUT_FOLDER, filename))
    output_path = os.path.realpath(OUTPUT_FOLDER)
    if os.path.commonpath([output_path, file_path]) != output_path:
        raise HTTPException(400, "Invalid file path")
    if not os.path.isfile(file_path):
        raise HTTPException(404, "STL model not found")
    return FileResponse(file_path, media_type="model/stl", filename=filename)


@app.get("/files/{filename}", dependencies=[Depends(require_auth)])
def download_cad_file(filename: str):
    allowed_extensions = {
        ".fcstd": "application/octet-stream",
        ".step": "application/step",
        ".stl": "model/stl",
    }
    ext = os.path.splitext(filename)[1].lower()
    if ext not in allowed_extensions or os.path.basename(filename) != filename:
        raise HTTPException(400, "Unsupported or invalid filename")
    file_path = os.path.realpath(os.path.join(OUTPUT_FOLDER, filename))
    output_path = os.path.realpath(OUTPUT_FOLDER)
    if os.path.commonpath([output_path, file_path]) != output_path:
        raise HTTPException(400, "Invalid file path")
    if not os.path.isfile(file_path):
        raise HTTPException(404, "CAD file not found")
    return FileResponse(file_path, media_type=allowed_extensions[ext], filename=filename)
