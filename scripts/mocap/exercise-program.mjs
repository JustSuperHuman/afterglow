// The exercise demos: which library clip, on which studio character, with what in the hands.
// Shared by the film (exercise-demo.mjs), its check (exercise_check.py reads the list the film writes) and the web page
// (exercise-web.mjs).
// prop: equipment held in the character's hands (the grip is solved on the character's own hand).
// symmetric: both hands do the same thing, so the turn of each wrist (hidden by the equipment) is
// averaged with the other's mirror image. Where the arms point stays as captured.
// top: the height the picture must fit, in stage units (a performer is 2.5; arms overhead reach about 3.3).
export const exercises = [
  { slug: 'barbell-deadlift-grey-female', name: 'Barbell Deadlift', model: 'mr-color', performer: 'Mr. Color', prop: 'barbell', symmetric: true, top: 2.65 },
  { slug: 'lunge-grey-female', name: 'Lunge', model: 'ms-color', performer: 'Ms. Color', top: 2.65 },
  { slug: 'dumbbell-standing-overhead-press-grey-female', name: 'Dumbbell Overhead Press', model: 'mr-color', performer: 'Mr. Color', prop: 'dumbbells', symmetric: true, top: 3.3 },
  { slug: 'dumbbell-front-squat-fullcolor-female', name: 'Dumbbell Front Squat', model: 'ms-color', performer: 'Ms. Color', prop: 'dumbbells', symmetric: true, top: 2.65 },
  { slug: 'dumbbell-standing-lateral-raise-grey-female', name: 'Dumbbell Lateral Raise', model: 'mr-color', performer: 'Mr. Color', prop: 'dumbbells', symmetric: true, top: 2.8 },
  { slug: 'lunge-grey-female', name: 'Lunge', model: 'mr-color', performer: 'Mr. Color', top: 2.65 },
];

// Arm-heavy set (2026-11-14, after the designer's shoulder and arm sculpt): presses, raises, curls and a row.
//   node scripts/mocap/exercise-demo.mjs --program arms
export const armExercises = [
  { slug: 'dumbbell-standing-overhead-press-grey-female', name: 'Dumbbell Overhead Press', model: 'mr-color', performer: 'Mr. Color', prop: 'dumbbells', symmetric: true, top: 3.3 },
  { slug: 'dumbbell-standing-arnold-press-grey-male', name: 'Standing Arnold Press', model: 'ms-color', performer: 'Ms. Color', prop: 'dumbbells', symmetric: true, top: 3.3 },
  { slug: 'barbell-standing-shoulders-press-grey-male', name: 'Barbell Overhead Press', model: 'mr-color', performer: 'Mr. Color', prop: 'barbell', symmetric: true, top: 3.3 },
  { slug: 'dumbbell-standing-lateral-raise-grey-female', name: 'Dumbbell Lateral Raise', model: 'ms-color', performer: 'Ms. Color', prop: 'dumbbells', symmetric: true, top: 2.8 },
  { slug: 'dumbbell-hammer-curl-fullcolor-female', name: 'Dumbbell Hammer Curl', model: 'ms-color', performer: 'Ms. Color', prop: 'dumbbells', symmetric: true, top: 2.65 },
  { slug: 'dumbbell-standing-wide-bicep-curl-fullcolor-female', name: 'Wide Bicep Curl', model: 'mr-color', performer: 'Mr. Color', prop: 'dumbbells', symmetric: true, supinate: true, top: 2.65 },
  { slug: 'barbell-bent-over-row-grey-female', name: 'Barbell Bent-Over Row', model: 'mr-color', performer: 'Mr. Color', prop: 'barbell', symmetric: true, top: 2.65, yaw: 75 },
];
