"""Matched metric and parallel pipe thread geometry and screw-motion inputs."""

from dataclasses import dataclass
from math import cos, isfinite, radians, sin, sqrt, tan, tau

from bd_warehouse.thread import BSPPThread, IsoThread, WhitworthThread
from build123d import Axis, Compound, Helix, Keep, Location, Plane, Polyline, Pos, Shape, Solid, Vector, Wire, make_face
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipeShell
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt

from solid_geometry import EPS, boolean_shape, closed_solid


@dataclass(frozen=True)
class ThreadProfile:
    standard: str
    designation: str
    major_mm: float
    pitch_mm: float
    flank_angle: float
    hand: str
    diametral_play_mm: float
    pipe: bool = False
    pipe_class: str | None = None
    root_flat_mm: float = 0.0

    @property
    def depth_mm(self):
        ratio = 0.640327 if self.pipe else 5 / 8 * sqrt(3) / 2
        return ratio * self.pitch_mm

    @property
    def axial_play_estimate_mm(self):
        return self.diametral_play_mm * tan(radians(self.flank_angle / 2))

    @classmethod
    def metric(cls, diameter_mm, pitch_mm, *, play_mm, hand="right"):
        if not all(isfinite(x) and x > 0 for x in (diameter_mm, pitch_mm)) or diameter_mm <= 2 * pitch_mm:
            raise ValueError("metric thread needs a positive diameter greater than twice the pitch")
        return cls("ISO 68-1 / ISO 724:2023 basic profile", f"M{diameter_mm:g} x {pitch_mm:g}",
                   diameter_mm, pitch_mm, 60, hand, play_mm)

    @classmethod
    def parallel_pipe(cls, size, *, play_mm, hand="right", root_flat_mm=0.0):
        # Load the same nominal diameter and pitch as the pinned ISO 228 table.
        basic = BSPPThread(size, length=2.0, simple=True)
        male_pitch = basic.basic_pitch_diameter - play_mm
        chosen = "A"
        if male_pitch < basic.pitch_diameter_limits[0] - EPS:
            class_b = BSPPThread(size, length=2.0, simple=True, tolerance_class="B")
            if male_pitch < class_b.pitch_diameter_limits[0] - EPS:
                raise ValueError("pipe allowance places the external pitch diameter outside classes A and B")
            chosen = "B"
        if basic.basic_major_diameter - play_mm < basic.major_diameter_limits[0] - EPS:
            raise ValueError("pipe allowance places the external major diameter outside ISO 228 limits")
        internal = BSPPThread(size, length=2.0, simple=True, external=False)
        if basic.basic_minor_diameter + 2 * root_flat_mm > internal.minor_diameter_limits[1] + EPS:
            raise ValueError("root truncation places the internal crest outside ISO 228 limits")
        return cls("ISO 228-1:2000 basic Whitworth profile", basic.thread_size, basic.basic_major_diameter,
                   basic.pitch, 55, hand, play_mm, pipe=True, pipe_class=chosen, root_flat_mm=root_flat_mm)

    def __post_init__(self):
        if self.hand not in ("right", "left") or not isfinite(self.diametral_play_mm):
            raise ValueError("thread hand must be right or left and clearance finite")
        if not EPS < self.diametral_play_mm < self.depth_mm:
            raise ValueError("diametral thread play must be positive and smaller than the radial thread depth")
        if not isfinite(self.root_flat_mm) or not 0 <= self.root_flat_mm <= self.diametral_play_mm / 2:
            raise ValueError("pipe root truncation must lie between zero and the radial thread play")

    def ends(self, length, chamfer_mm, runout_mm):
        chamfer = 0.65 * self.pitch_mm if chamfer_mm is None else chamfer_mm
        runout = 0.65 * self.pitch_mm if runout_mm is None else runout_mm
        if not all(isfinite(x) and x > EPS for x in (length, chamfer, runout)):
            raise ValueError("thread length, chamfer and run-out must be positive millimetres")
        if length - chamfer - runout < self.pitch_mm:
            raise ValueError("leave at least one full pitch between chamfer and run-out")
        return chamfer, runout

    def _tooth(self):
        pitch = self.pitch_mm
        tooth = WhitworthThread(self.major_mm, pitch, 2 * pitch, interference=0.12 * pitch,
                                simple=True).thread_profile
        # Clip the buried valley wings. The carrier fills them and adjacent
        # turns no longer share a coincident below-root swept wall.
        reach = 0.494 * pitch
        tooth = tooth.split(Plane.YZ.offset(reach), keep=Keep.BOTTOM)
        return tooth.split(Plane.YZ.offset(-reach), keep=Keep.TOP)

    def _threaded_cylinder(self, length, shift):
        pitch, radius = self.pitch_mm, self.major_mm / 2 + shift
        root = radius - self.depth_mm
        if not self.pipe:
            ridge = IsoThread(self.major_mm, pitch, length, external=True, hand="right",
                              end_finishes=("square", "square"), manufacturing_compensation=-shift)
            core = Solid.make_cylinder(root, length)
            thread = closed_solid(core.fuse(*ridge.solids()), "metric thread cylinder")
            return thread if self.hand == "right" else thread.mirror(Plane.XZ)
        helix = Helix(pitch=pitch, height=length + 2 * pitch, radius=root, center=(0, 0, -pitch))
        profile = Plane((root, 0, -pitch), x_dir=(0, 0, 1), z_dir=(0, 1, 0)) * self._tooth()
        sweep = BRepOffsetAPI_MakePipeShell(Wire(helix).wrapped)
        sweep.SetMode(gp_Dir(0, 0, 1))  # fixed binormal keeps the tooth in the axial plane
        sweep.Add(profile.outer_wire().wrapped, False, False)
        sweep.Build()
        if not sweep.IsDone() or not sweep.MakeSolid():
            raise ValueError("the CAD kernel could not sweep the thread")
        rib = Solid(TopoDS.Solid(sweep.Shape()))
        crop = Solid.make_cylinder(radius + pitch, length)
        rib = Shape.cast(boolean_shape(BRepAlgoAPI_Common, rib.wrapped, crop.wrapped))
        core = Solid.make_cylinder(root + self.root_flat_mm, length)
        thread = closed_solid(Shape.cast(boolean_shape(BRepAlgoAPI_Fuse, core.wrapped, rib.wrapped)), "thread cylinder")
        return thread if self.hand == "right" else thread.mirror(Plane.XZ)

    def _checked_flanks(self, shape, name, first, last, radius):
        """Check that both axial stations retain the given handed profile after trimming."""
        shape = closed_solid(shape, name)
        cut = IntCurvesFace_ShapeIntersector()
        cut.Load(shape.wrapped, EPS)
        z = (first + last) / 2 - self.pitch_mm / 8
        low, high = radius - 1.15 * self.depth_mm, radius + 0.15 * self.depth_mm
        offset = 3 if self.hand == "right" else -3

        def ring(height, shift):
            result = []
            for i in range(12):
                angle = 0.123 + tau * (i + shift) / 12
                cut.Perform(gp_Lin(gp_Pnt(0, 0, height), gp_Dir(cos(angle), sin(angle), 0)), low, high)
                if not cut.IsDone() or not cut.NbPnt():
                    raise ValueError(f"{name}: helical flanks missing in the full-depth band")
                result.append(min(cut.WParameter(j) for j in range(1, cut.NbPnt() + 1)))
            return result

        first_ring, second_ring = ring(z, 0), ring(z + self.pitch_mm / 4, offset)
        if any(max(row) - min(row) < 0.35 * self.depth_mm for row in (first_ring, second_ring)):
            raise ValueError(f"{name}: helical flanks missing in the full-depth band")
        if max(abs(a - b) for a, b in zip(first_ring, second_ring)) > max(80 * EPS, 0.025 * self.pitch_mm):
            raise ValueError(f"{name}: sampled flanks disagree with the specified pitch or hand")
        return shape

    def external(self, length, *, start_mm=0, chamfer_mm=None, runout_mm=None):
        """External screw shank. Entry is at the low-Z end, undercut at high Z."""
        chamfer, runout = self.ends(length, chamfer_mm, runout_mm)
        shift = -self.diametral_play_mm / 2
        radius = self.major_mm / 2 + shift
        root = radius - self.depth_mm
        thread = self._threaded_cylinder(length, shift)
        crown = radius + 0.005 * self.pitch_mm  # clear the swept crown between the end trims
        # On the rounded pipe root, continue the fade into a shallow relief.
        # Ending exactly at the root makes three trimmed faces meet tangentially.
        relief = root - 0.1 * self.depth_mm if self.pipe else root
        envelope = radial_solid(((0, root - 0.2 * self.depth_mm), (chamfer, crown),
                                 (length - runout, crown), (length, relief)))
        shaft = Shape.cast(boolean_shape(BRepAlgoAPI_Common, thread.wrapped, envelope.wrapped))
        shaft = self._checked_flanks(shaft, "external thread", chamfer, length - runout, radius)
        return Pos(0, 0, start_mm) * shaft

    def internal(self, blank, length, *, start_mm=0, chamfer_mm=None, runout_mm=None):
        """Cut a complementary female thread with the entry at the high-Z end."""
        chamfer, runout = self.ends(length, chamfer_mm, runout_mm)
        radius = self.major_mm / 2
        root = radius - self.depth_mm
        thread = self._threaded_cylinder(length, 0)
        crown = radius + 0.005 * self.pitch_mm
        envelope = radial_solid(((0, root), (runout, crown), (length, crown)))
        trimmed = Shape.cast(boolean_shape(BRepAlgoAPI_Common, thread.wrapped, envelope.wrapped))
        mouth = Solid.make_cone(root, radius + 0.25 * self.depth_mm, chamfer,
                                Plane.XY.offset(length - chamfer))
        shell = Shape.cast(boolean_shape(BRepAlgoAPI_Cut, blank.wrapped, (Pos(0, 0, start_mm) * trimmed).wrapped))
        shell = Shape.cast(boolean_shape(BRepAlgoAPI_Cut, shell.wrapped, (Pos(0, 0, start_mm) * mouth).wrapped))
        return self._checked_flanks(shell, "internal thread", start_mm + runout,
                                    start_mm + length - chamfer, radius)

    def callout(self, body, *, external, where):
        from precision import Thread

        role = "external" if external else "internal"
        size = f"{self.designation} {self.pipe_class}" if self.pipe and external else self.designation
        if self.root_flat_mm:
            where = f"{where} Root truncation {self.root_flat_mm:.4g} mm radial in the matched profile."
        return Thread(body, self.standard, f"{size} {role} {self.hand.upper()}", self.pitch_mm,
                      "modelled", where, self.hand, role)


def radial_solid(stations):
    """Revolve a radius-by-height envelope built from straight segments."""
    points = [(0, 0, stations[0][0]), *((r, 0, z) for z, r in stations), (0, 0, stations[-1][0])]
    return Solid.revolve(make_face(Polyline(*points, close=True)).faces()[0], 360, Axis.Z)


@dataclass(frozen=True)
class ScrewMate:
    name: str
    moving: str
    fixed: str
    thread: ThreadProfile
    travel_mm: float
    axial_play_mm: tuple  # total, centred about the supplied assembled phase
    at_mm: tuple = (0, 0, 0)
    axis: tuple = (0, 0, 1)

    def removal(self):
        if not isfinite(self.travel_mm) or self.travel_mm <= 0:
            raise ValueError(f"{self.name}: give a positive screw removal travel in mm")
        pitch = self.thread.pitch_mm if self.thread.hand == "right" else -self.thread.pitch_mm
        return {"part": self.moving, "screw": {"axis": self.axis, "at_mm": self.at_mm, "pitch_mm": pitch,
                                              "turns": self.travel_mm / pitch}}

    def check_play(self, bodies, tolerance_mm3):
        lo, hi = self.axial_play_mm
        if not all(isfinite(x) for x in (lo, hi, *self.axis, *self.at_mm)) or not EPS < lo < hi < self.thread.pitch_mm:
            raise ValueError(f"{self.name}: give increasing positive axial-play limits below one pitch")
        axis = Vector(*self.axis)
        if axis.length <= EPS or self.moving == self.fixed:
            raise ValueError(f"{self.name}: the screw needs two bodies and a nonzero axis")
        axis = axis.normalized()
        moving, fixed = bodies[self.moving], bodies[self.fixed]
        results = []
        for offset in (-hi / 2, -lo / 2, lo / 2, hi / 2):
            displaced = Location(axis * offset) * moving
            overlap = Compound(boolean_shape(BRepAlgoAPI_Common, displaced.wrapped, fixed.wrapped))
            volume = sum(solid.volume for solid in overlap.solids())
            if (volume <= tolerance_mm3) != (abs(offset) == lo / 2):
                required = "clear" if abs(offset) == lo / 2 else "interference"
                raise ValueError(f"{self.name}: expected {required} at {offset:+g} mm axial offset; overlap {volume:g} mm³")
            results.append({"offset_mm": offset, "overlap_mm3": volume})
        return {"name": self.name, "moving": self.moving, "fixed": self.fixed, "hand": self.thread.hand,
                "diametral_play_mm": self.thread.diametral_play_mm, "axial_play_limits_mm": self.axial_play_mm,
                "axial_play_estimate_mm": self.thread.axial_play_estimate_mm, "tested": results,
                "motion": "run apart_check.py with the exported screw plan"}
