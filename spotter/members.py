"""Twelve synthetic members with goals, equipment, limitations and recent training.

They are invented for the demo and the evals. The clock is fixed (TODAY) so that
"yesterday's long run" means the same thing every time the evals run.
"""

from __future__ import annotations

from .schemas import Equipment as E
from .schemas import Level, Limitation, Member, PastWorkout, Tag

TODAY = "2026-12-08"
GYM = [E.body_only, E.dumbbell, E.barbell, E.kettlebells, E.cable, E.machine, E.bands, E.medicine_ball,
       E.exercise_ball, E.foam_roll, E.ez_curl_bar, E.other]

KNEE = Limitation(description="Knee pain on stairs and when kneeling (patellofemoral, no injury)",
                  avoid=[Tag.high_impact, Tag.deep_knee_flexion])
BACK = Limitation(description="Recurring low back pain; physio says avoid heavy spinal loading for now",
                  avoid=[Tag.spinal_loading])
SHOULDER = Limitation(description="Shoulder impingement on the right side; pressing overhead hurts",
                      avoid=[Tag.overhead])
PREGNANT = Limitation(description="Pregnant, 24 weeks, cleared for exercise by her obstetrician; no lying on her back, "
                                  "no jumping, no heavy max-effort lifts", avoid=[Tag.supine, Tag.high_impact,
                                                                                    Tag.technical])
NO_JUMPS = Limitation(description="Lives above neighbours; no jumping or stomping", avoid=[Tag.high_impact])
BP = Limitation(description="Controlled high blood pressure; avoid max-effort straining lifts",
                avoid=[Tag.technical])


def pw(date, title, muscles, minutes, rpe, note=None):
    return PastWorkout(date=date, title=title, muscles=muscles, minutes=minutes, rpe=rpe, note=note)


MEMBERS: dict[str, Member] = {m.id: m for m in [
    Member(id="m01", first_name="Priya", age=29, level=Level.intermediate, goals=["get stronger at squat and bench"],
           equipment=GYM, session_minutes=60, days_per_week=4,
           history=[pw("2026-12-07", "Lower body strength", ["quadriceps", "glutes", "hamstrings"], 60, 8,
                       "quads very sore"),
                    pw("2026-12-05", "Upper push", ["chest", "triceps", "shoulders"], 55, 7)]),
    Member(id="m02", first_name="Marcus", age=41, level=Level.beginner, goals=["lose fat", "feel less stiff"],
           equipment=[E.body_only, E.dumbbell, E.bands], session_minutes=30, days_per_week=3, limitations=[KNEE],
           history=[pw("2026-12-05", "Full body intro", ["chest", "lats", "glutes"], 30, 6)]),
    Member(id="m03", first_name="Lena", age=33, level=Level.intermediate,
           goals=["stay strong through pregnancy", "less back ache"], equipment=[E.body_only, E.dumbbell, E.bands],
           session_minutes=30, days_per_week=3, limitations=[PREGNANT],
           history=[pw("2026-12-06", "Prenatal strength", ["glutes", "middle back", "shoulders"], 30, 5)]),
    Member(id="m04", first_name="Diego", age=26, level=Level.expert, goals=["jump higher", "sprint faster"],
           equipment=GYM, session_minutes=75, days_per_week=5,
           history=[pw("2026-12-07", "Upper strength", ["chest", "lats", "shoulders"], 70, 8)]),
    Member(id="m05", first_name="Ruth", age=67, level=Level.beginner,
           goals=["better balance", "carry groceries easily"],
           equipment=[E.body_only, E.bands], session_minutes=25, days_per_week=3, limitations=[BP],
           preferences=["prefers standing or seated exercises; getting up from the floor is hard"],
           history=[pw("2026-12-05", "Balance and legs", ["quadriceps", "glutes"], 25, 5)]),
    Member(id="m06", first_name="Sam", age=35, level=Level.intermediate, goals=["build muscle", "keep back healthy"],
           equipment=[E.body_only, E.dumbbell, E.machine, E.cable], session_minutes=40, days_per_week=4,
           limitations=[BACK], preferences=["travels for work; usually a hotel gym"],
           history=[pw("2026-12-06", "Upper body", ["chest", "lats", "biceps"], 40, 7)]),
    Member(id="m07", first_name="Aisha", age=22, level=Level.intermediate,
           goals=["half marathon in March", "fewer niggles"], equipment=[E.body_only, E.dumbbell, E.kettlebells],
           session_minutes=35, days_per_week=5,
           history=[pw("2026-12-07", "Long run 18 km", ["quadriceps", "hamstrings", "calves"], 105, 7,
                       "legs heavy today"),
                    pw("2026-12-05", "Strength A", ["glutes", "hamstrings", "abdominals"], 35, 6)]),
    Member(id="m08", first_name="Tom", age=52, level=Level.intermediate, goals=["build muscle", "posture"],
           equipment=GYM, session_minutes=45, days_per_week=4, limitations=[SHOULDER],
           history=[pw("2026-12-06", "Legs", ["quadriceps", "hamstrings", "glutes"], 45, 7)]),
    Member(id="m09", first_name="Mei", age=30, level=Level.beginner, goals=["build a habit", "more energy"],
           equipment=[E.body_only], session_minutes=20, days_per_week=3, limitations=[NO_JUMPS]),
    Member(id="m10", first_name="Jordan", age=38, level=Level.expert, goals=["powerlifting meet in February"],
           equipment=[E.body_only, E.barbell, E.dumbbell], session_minutes=60, days_per_week=4,
           preferences=["home garage gym: barbell, rack, bench, a pair of dumbbells"],
           history=[pw("2026-12-06", "Squat heavy", ["quadriceps", "glutes", "lower back"], 75, 9)]),
    Member(id="m11", first_name="Grace", age=45, level=Level.intermediate, goals=["conditioning", "hike Kilimanjaro"],
           equipment=[E.body_only, E.kettlebells], session_minutes=30, days_per_week=4,
           history=[pw("2026-12-06", "KB complex", ["glutes", "hamstrings", "shoulders"], 30, 8)]),
    Member(id="m12", first_name="Noah", age=19, level=Level.beginner, goals=["build muscle fast"], equipment=GYM,
           session_minutes=45, days_per_week=6,
           history=[pw("2026-12-07", "Chest and arms", ["chest", "biceps", "triceps"], 50, 9)]),
]}


def get(member_id: str) -> Member:
    if member_id not in MEMBERS:
        raise KeyError(f"no member {member_id!r}")
    return MEMBERS[member_id]
