using System.Numerics;
using Afterglow.Core.Models;

namespace Afterglow.Core.Animation;

public readonly record struct FacialPose(float Blink, Vector2 Gaze, float Smile, float Cheek, float Brow);

/// <summary>Small, held glances and irregular blinks reconstructed from song time.</summary>
public sealed class FacialAnimation
{
    private readonly CharacterModel model;
    private readonly uint seed;
    private readonly List<(int Node, int Shape, string Control)> shapes = [];
    private readonly List<int> eyes = [];
    private readonly List<(int Node, float Angle)> lids = [];
    private readonly List<(int Node, Vector3 Delta, bool Cheek)> muscles = [];
    public FacialPose Current { get; private set; }
    public int Variant { get; set; }
    public string MouthPose { get; set; } = "neutral";
    public bool CanPoseMouth => shapes.Any(s => s.Control == "mouthOpen");
    public bool CanBlink => shapes.Any(s => s.Control.StartsWith("blink")) || lids.Count > 0;
    public int EyeCount => eyes.Count;
    public bool CanSmile => shapes.Any(s => s.Control == "smile") || muscles.Any(m => !m.Cheek);

    public FacialAnimation(CharacterModel model)
    {
        this.model = model;
        seed = 2166136261;
        foreach (var c in model.Name) seed = unchecked((seed ^ c) * 16777619);
        foreach (var (node, index) in model.Nodes.Select((n, i) => (n, i)))
        for (var i = 0; i < node.MorphNames.Length; i++)
        {
            var control = CharacterModel.Canonical(node.MorphNames[i]) switch
            {
                "blink" or "eyesclosed" => "blink",
                "blinkleft" or "eyeblinkleft" or "eyeblinkl" => "blinkLeft",
                "blinkright" or "eyeblinkright" or "eyeblinkr" => "blinkRight",
                "smile" or "mouthsmileleft" or "mouthsmileright" or "mouthsmilel" or "mouthsmiler" => "smile",
                "cheekraise" or "cheeksquintleft" or "cheeksquintright" => "cheek",
                "browrelax" or "browinnerup" => "brow",
                "mouthopen" => "mouthOpen",
                "mouthah" => "mouthAh",
                "mouthoh" => "mouthOh",
                "mouthwide" => "mouthWide",
                _ => ""
            };
            if (control.Length > 0) shapes.Add((index, i, control));
        }
        int Bone(string name) => model.Rig.GetValueOrDefault(CharacterModel.Canonical(name), -1);
        foreach (var side in new[] { "L", "R" })
        {
            foreach (var name in new[] { $"CC_Base_{side}_Eye", $"c_eye.{side.ToLowerInvariant()}", $"eye.{side}", $"{side}_Eye" })
            {
                var node = Bone(name);
                if (node >= 0) { eyes.Add(node); break; }
            }
            // These rigs put their deforming lid joints at the eyeball pivot.
            // Rotate over the globe; translating them would cut through it.
            if (!shapes.Any(s => s.Control is "blink" || s.Control == "blink" + (side == "L" ? "Left" : "Right")))
            {
                foreach (var part in new[] { "", "Inner", "Outer" })
                {
                    AddLid($"eyelidUpper{part}.{side}", .57f);
                    AddLid($"eyelidLower{part}.{side}", -.14f);
                }
                for (var i = 1; i <= 3; i++)
                {
                    AddLid($"c_eyelid_top_0{i}.{side.ToLowerInvariant()}", .62f);
                    AddLid($"c_eyelid_bot_0{i}.{side.ToLowerInvariant()}", -.16f);
                }
            }
            if (eyes.Count > 0)
            {
                var sign = side == "L" ? 1 : -1;
                if (!shapes.Any(s => s.Control == "smile"))
                    AddMuscle([$"c_lips_smile.{side.ToLowerInvariant()}", $"lipCorner.{side}", $"{side}_LipCorner_01"], new(sign * .0014f, .0038f, -.00015f), false);
                if (!shapes.Any(s => s.Control == "cheek"))
                    AddMuscle([$"c_cheek_smile.{side.ToLowerInvariant()}", $"cheekUpper.{side}"], new(0, .0018f, 0), true);
            }
        }
        void AddLid(string name, float angle)
        {
            var node = Bone(name);
            if (node >= 0) lids.Add((node, angle));
        }
        void AddMuscle(string[] names, Vector3 delta, bool cheek)
        {
            var node = names.Select(Bone).FirstOrDefault(i => i >= 0, -1);
            if (node < 0) return;
            var parent = model.Nodes[node].Parent;
            Matrix4x4.Invert(parent >= 0 ? model.Nodes[parent].World : Matrix4x4.Identity, out var inverse);
            muscles.Add((node, Vector3.TransformNormal(delta / model.Scale, inverse), cheek));
        }
    }

    private static float Smooth(double value)
    {
        var x = (float)Math.Clamp(value, 0, 1);
        return x * x * (3 - 2 * x);
    }
    private static float Hash(int cell, uint seed, uint salt)
    {
        var n = unchecked((uint)cell * 747796405u + seed + salt * 2891336453u);
        n = unchecked((n ^ (n >> 16)) * 2246822519u);
        n = unchecked((n ^ (n >> 13)) * 3266489917u);
        return (n ^ (n >> 16)) / (float)uint.MaxValue;
    }
    public static FacialPose Sample(double time, uint seed, float energy = .4f)
    {
        time = double.IsFinite(time) ? Math.Max(0, time) : 0;
        float H(int cell, uint salt) => Hash(cell, seed, salt);
        const double cellSize = 4.4;
        var cell = (int)Math.Floor(time / cellSize);
        float blink = 0;
        float Closure(double start, int i)
        {
            var elapsed = time - start;
            var close = .055 + H(i, 4) * .025;
            var hold = .018 + H(i, 5) * .018;
            var open = .10 + H(i, 6) * .055;
            if (elapsed < 0 || elapsed >= close + hold + open) return 0;
            return elapsed < close ? Smooth(elapsed / close) : elapsed < close + hold ? 1 : 1 - Smooth((elapsed - close - hold) / open);
        }
        for (var i = Math.Max(0, cell - 1); i <= cell + 1; i++)
        {
            var start = i * cellSize + .65 + H(i, 1) * 2.9;
            blink = Math.Max(blink, Closure(start, i));
            if (H(i, 2) < .12) blink = Math.Max(blink, Closure(start + .30 + H(i, 3) * .10, i));
        }
        // Fixate for seconds, then make one quick eased saccade. Most targets
        // return to centre. There is no frame noise or perpetual eye orbit.
        double GazeStart(int i) => i * 3.2 + .45 + H(i, 10) * 1.35;
        var fixation = (int)Math.Floor(time / 3.2);
        if (time < GazeStart(fixation)) fixation--;
        Vector2 Target(int i) => i < 0 || H(i, 11) < .52 ? Vector2.Zero : new((H(i, 12) * 2 - 1) * .065f, (H(i, 13) * 2 - 1) * .028f);
        var gaze = Vector2.Lerp(Target(fixation - 1), Target(fixation), Smooth((time - GazeStart(fixation)) / .12));
        energy = float.IsFinite(energy) ? Math.Clamp(energy, 0, 1) : .4f;
        // A smile is a gesture: build, hold, then relax. Long neutral intervals
        // and irregular timing avoid a permanent grin or a mechanical sine wave.
        const double expressionCell = 11.6;
        var expression = (int)Math.Floor(time / expressionCell);
        float warmth = 0;
        for (var i = Math.Max(0, expression - 1); i <= expression; i++)
        {
            var elapsed = time - (i * expressionCell + .8 + H(i, 30) * 2.6);
            var rise = 1.1 + H(i, 31) * .65;
            var hold = .9 + H(i, 32) * 1.4;
            var relax = 2.0 + H(i, 33) * 1.1;
            if (elapsed < 0 || elapsed >= rise + hold + relax) continue;
            var envelope = elapsed < rise ? Smooth(elapsed / rise) : elapsed < rise + hold ? 1 : 1 - Smooth((elapsed - rise - hold) / relax);
            warmth = Math.Max(warmth, envelope * (.76f + H(i, 34) * .22f));
        }
        return new(blink, gaze, .06f + .84f * warmth * (.97f + .03f * energy), .06f + .42f * warmth, .08f + .12f * warmth);
    }

    public FacialPose SampleAt(double time, float energy = .4f) => Sample(time, unchecked(seed + (uint)Variant * 2654435761u), energy);

    public void Apply(double time, float energy = .4f)
    {
        Current = SampleAt(time, energy);
        foreach (var (node, shape, control) in shapes)
        {
            var amount = control switch
            {
                "blink" or "blinkLeft" or "blinkRight" => Math.Max(Current.Blink, .05f * Current.Smile),
                "smile" => Current.Smile,
                "cheek" => Current.Cheek,
                "brow" => Current.Brow,
                "mouthOpen" => MouthPose == "soft" ? 1 : 0,
                "mouthAh" => MouthPose == "ah" ? 1 : 0,
                "mouthOh" => MouthPose == "oh" ? 1 : 0,
                "mouthWide" => MouthPose == "wide" ? 1 : 0,
                _ => 0
            };
            var rest = model.Nodes[node].RestMorphWeights[shape];
            model.Nodes[node].MorphWeights[shape] = rest + (1 - rest) * amount;
        }
        foreach (var index in eyes) Rotate(index, Current.Gaze.Y, Current.Gaze.X);
        foreach (var (index, angle) in lids) Rotate(index, angle * Math.Max(Current.Blink, .05f * Current.Smile), 0);
        foreach (var (index, delta, cheek) in muscles) model.Nodes[index].Position += delta * (cheek ? Current.Cheek : Current.Smile);
        if (eyes.Count > 0 || lids.Count > 0 || muscles.Count > 0) model.UpdateWorld();
    }
    private void Rotate(int index, float pitch, float yaw)
    {
        var node = model.Nodes[index];
        var axis = node.RestWorldRotation;
        var delta = Quaternion.CreateFromYawPitchRoll(yaw, pitch, 0);
        node.Rotation = Quaternion.Normalize(node.Rotation * Quaternion.Inverse(axis) * delta * axis);
    }
}
