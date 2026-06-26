# Build a Ray Tracer in Python — Part 2: A World of Objects, and Smoothing the Edges

> [!RECALL]
> Quick recall before we continue: in Part 1, `hit_sphere` returned the *smaller* root of the quadratic, `h - √discriminant`, rather than the larger one. Why the smaller root specifically — what does it mean geometrically, and what would the larger root represent instead?

Part 1 left you with one sphere, one light, and code where the sphere's center, radius, and color are all hardcoded directly into `ray_color`. That's fine for one object. It falls apart the moment you want two. Right now, adding a second sphere means copy-pasting the entire `hit_sphere` call and writing a second `if` branch by hand — and a third object means a third branch, by which point `ray_color` is an unmaintainable wall of near-duplicate code that nobody, including you in a week, wants to touch.

By the end of this part you'll have a scene that holds an arbitrary list of spheres — a red sphere floating above a sprawling "ground," itself just a sphere so large its curvature is invisible — picked apart by a single generalized hit-test function. You'll also fix the jagged, stair-stepped edges visible around the sphere's silhouette by firing multiple rays per pixel and averaging the results, a technique called antialiasing.

## What you'll build

The same red sphere from Part 1, now resting on a visible ground plane, with both objects represented as entries in a single Python list rather than special-cased branches. The render loop fires several dozen rays per pixel instead of one, nudging each ray's target by a small random offset and averaging the resulting colors — which turns the hard, jagged edge of the sphere into a smooth, slightly blurred transition, the same way antialiasing softens text on a screen.

## Prerequisites

- Part 1 of this tutorial, completed and working — this part edits `render.py` in place
- The same toolchain: Python 3.14.6 and [NumPy 2.5.0](https://numpy.org/doc/stable/release.html)
- Comfort with Part 1's vector math (dot products, normalization) and the ray-sphere quadratic

## One shape, many instances: a `Sphere` class

Part 1's `hit_sphere` took a hardcoded center and radius as arguments every time it was called. To hold a *list* of spheres, each sphere needs to carry its own center, radius, and color as data, so the hit-test loop can ask each one in turn "did I hit you?" without the caller needing to know anything sphere-specific in advance.

```python
class Sphere:
    def __init__(self, center: np.ndarray, radius: float, color: np.ndarray):
        self.center = center
        self.radius = radius
        self.color = color

    def hit(self, ray: Ray, t_min: float, t_max: float) -> float | None:
        oc = self.center - ray.origin
        a = np.dot(ray.direction, ray.direction)
        h = np.dot(ray.direction, oc)
        c = np.dot(oc, oc) - self.radius * self.radius
        discriminant = h * h - a * c
        if discriminant < 0:
            return None
        sqrt_d = np.sqrt(discriminant)
        for t in ((h - sqrt_d) / a, (h + sqrt_d) / a):
            if t_min < t < t_max:
                return t
        return None
```

Two things changed from Part 1's `hit_sphere`, and both matter. First, `hit` now returns `None` instead of `-1.0` for "no hit" — Part 1's exercises flagged that sentinel-value pattern as worth fixing, and this is that fix: `None` can't be mistaken for a valid (if unusual) negative `t`, the way `-1.0` technically could. Second, `hit` now checks *both* roots against a `[t_min, t_max]` interval instead of always returning the smaller one. That matters once the camera can be *inside* an object's near-side: if the smaller root is behind the camera (less than `t_min`) but the larger one is still ahead, the old code would silently miss a valid hit. You won't see that case yet with this scene, but the moment a future part adds camera movement, it becomes the difference between a correct render and unexplained holes in your geometry.

> [!HEADS-UP]
> `t_min` isn't just "zero, to stay in front of the camera." Set it to exactly `0` and a ray that bounces off a surface (a feature this tutorial gets to in a later part) can re-detect the same surface it just left, due to floating-point rounding placing the bounce origin a hair *inside* the object. That's the classic "shadow acne" bug — speckled dark noise across what should be a smooth surface. [Ray Tracing in One Weekend](https://raytracing.github.io/books/RayTracingInOneWeekend.html#sec:fixing-shadow-acne) sidesteps it by using `t_min = 0.001` instead of `0` everywhere a ray is cast. There's no bounce yet in this part, so it won't bite today — but get in the habit now, because the bug it prevents is genuinely confusing to debug later, and by then you'll have forgotten this paragraph.

## A world that's just a list

With `Sphere` holding its own data, the "world" is nothing more exotic than a Python list, and finding the closest hit is a linear scan that keeps shrinking the valid `t_max` as it finds nearer and nearer objects — which automatically gives you correct occlusion (closer objects hiding farther ones) for free, with no explicit "is this in front of that" logic anywhere:

```python
def hit_world(world: list[Sphere], ray: Ray, t_min: float, t_max: float):
    closest_hit = None
    closest_t = t_max
    for obj in world:
        t = obj.hit(ray, t_min, closest_t)
        if t is not None:
            closest_t = t
            closest_hit = (obj, t)
    return closest_hit
```

Each iteration narrows the search to "closer than anything found so far" by passing `closest_t` (not the original `t_max`) as the upper bound to the next object's `hit` call. An object behind something already found simply can't return a `t` that passes the check — it's mathematically excluded, not filtered out after the fact.

Build the scene as a list of two spheres — the familiar red one, and a second sphere positioned and sized to act as a ground plane:

```python
world = [
    Sphere(np.array([0.0, 0.0, -1.0]), 0.5, np.array([0.9, 0.2, 0.2])),
    Sphere(np.array([0.0, -100.5, -1.0]), 100.0, np.array([0.3, 0.6, 0.2])),
]
```

> [!ASIDE]
> A radius-100 sphere centered 100.5 units below the origin sounds like overkill for "a floor," but it's the standard trick — [Ray Tracing in One Weekend uses exactly this setup](https://raytracing.github.io/books/RayTracingInOneWeekend.html#sec:some-new-c++-features) for its ground. The math is identical to any other sphere; nothing about `hit` needs a special "is this a plane" case. The sphere's surface sits at `y = -0.5`, just below the small sphere resting at the origin, and because the camera only ever looks at a few units of that surface at a time, the curvature across that visible patch is far too gentle to notice — over a 100-unit radius, a few units of arc looks flat to the eye.

## Rewriting `ray_color` to use the world

Part 1's `ray_color` hardcoded a single sphere's center and radius inline. Now it asks `hit_world` instead, and shades whichever object came back using *that object's own* color:

```python
def ray_color(ray: Ray, world: list[Sphere]) -> np.ndarray:
    hit = hit_world(world, ray, 0.001, float("inf"))
    if hit is not None:
        obj, t = hit
        normal = unit_vector(ray.at(t) - obj.center)
        light_direction = unit_vector(np.array([-1.0, 1.0, 1.0]))
        intensity = max(0.0, np.dot(normal, light_direction))
        ambient = 0.1
        return obj.color * (ambient + (1.0 - ambient) * intensity)
    return sky_color(ray)
```

Notice `t_min` is `0.001` here, not `0` — the shadow-acne guard from the heads-up above, applied even though nothing bounces yet. The shading math itself is unchanged from Part 1; only `obj.color` and `obj.center` are now read from whichever sphere `hit_world` found, instead of being hardcoded.

Wire it into the render loop in place of the old single-sphere `ray_color`:

```python
pixels = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3))
for j in range(IMAGE_HEIGHT):
    for i in range(IMAGE_WIDTH):
        ray = get_ray(i, j)
        pixels[j, i] = ray_color(ray, world)
write_ppm("output.ppm", pixels)
```

Run it: `python3 render.py`. You should see the same red sphere as before, now resting on a green-tinted ground that fills the lower half of the frame, with a visible (if subtle) horizon line where the ground sphere's silhouette meets the sky.

## The jagged edge, and why one ray per pixel can't fix it

Look closely at the sphere's silhouette in that render — particularly where it meets the sky — and you'll see a stair-stepped edge, not a smooth curve. That's **aliasing**: each pixel asks "does the ray through my exact center hit the sphere, yes or no," which is a hard boolean with no room for a pixel that's *half* covered by the sphere's edge. A pixel either gets the sphere's full color or none of it, and the boundary between those two outcomes follows the sphere's curve in coarse, blocky jumps.

The fix doesn't require detecting partial coverage analytically — it's enough to **ask the same question many times with slightly different rays**, and average the answers. Fire `samples_per_pixel` rays through each pixel, each one nudged by a small random offset within that pixel's square footprint on the viewport, and average the resulting colors. A pixel straddling the sphere's edge will get some samples that hit (red) and some that miss (sky-colored), and the average lands somewhere between the two — a smooth gradient instead of a hard edge.

```mermaid
flowchart LR
  P["one pixel"] --> S1["sample 1: hits sphere"]
  P --> S2["sample 2: misses, hits sky"]
  P --> S3["sample 3: hits sphere"]
  S1 --> Avg["average → blended color"]
  S2 --> Avg
  S3 --> Avg
```

```python
SAMPLES_PER_PIXEL = 50

def get_ray(i: int, j: int) -> Ray:
    offset_u = np.random.uniform(-0.5, 0.5)
    offset_v = np.random.uniform(-0.5, 0.5)
    pixel_sample = (
        pixel00_loc
        + (i + offset_u) * pixel_delta_u
        + (j + offset_v) * pixel_delta_v
    )
    direction = pixel_sample - camera_center
    return Ray(camera_center, direction)
```

That's the only change `get_ray` needs — instead of always sampling the exact pixel center, it samples a random point within `[-0.5, 0.5]` of it, in pixel-delta units, which (per [Ray Tracing in One Weekend's antialiasing chapter](https://raytracing.github.io/books/RayTracingInOneWeekend.html#sec:some-random-number-utilities)) corresponds exactly to "anywhere inside this pixel's square."

Now update the render loop to call `get_ray` multiple times per pixel and average:

```python
pixels = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3))
for j in range(IMAGE_HEIGHT):
    for i in range(IMAGE_WIDTH):
        color_sum = np.zeros(3)
        for _ in range(SAMPLES_PER_PIXEL):
            ray = get_ray(i, j)
            color_sum += ray_color(ray, world)
        pixels[j, i] = color_sum / SAMPLES_PER_PIXEL
write_ppm("output.ppm", pixels)
```

A first attempt at this often looks like calling `get_ray(i, j)` once and just adding the *same* color `SAMPLES_PER_PIXEL` times — which compiles, runs, and produces a value-for-value identical image to the unsampled version, because averaging N copies of the same number is that number. The averaging only does anything once each sample actually uses a fresh random offset, which is why `get_ray` — not the averaging loop — is where the real fix lives.

> [!HEADS-UP]
> `SAMPLES_PER_PIXEL = 50` means every pixel now does 50x the work it did in Part 1 — a render that took a second now takes closer to a minute at this resolution, purely from the nested Python loop. That's the trade this part is making deliberately: cleaner edges for slower renders. If 400×225 starts feeling sluggish on your machine, drop `SAMPLES_PER_PIXEL` to `10` for fast iteration while you're developing, and bump it back up before a final render — the edges visibly sharpen between 10 and 50 samples, with diminishing returns well before 100.

## Checkpoint

> [!PREDICT]
> Before you run this: with `SAMPLES_PER_PIXEL = 50` and a random offset on every sample, will running `render.py` twice in a row, without changing any code, produce two byte-for-byte identical `output.ppm` files?

**Run this to verify your work so far:**

```bash
python3 render.py
```

Expected output: the same red sphere on green ground from before, but with visibly smoother, slightly soft edges around the sphere's silhouette instead of a stair-stepped boundary — and the render takes noticeably longer than Part 1's instant single-sample version.

**Likely errors:**
- If the edges still look exactly as jagged as before, check that `get_ray` is genuinely being called once per *sample* inside the inner loop, not once per pixel outside it — a misplaced `ray = get_ray(i, j)` line above the `for _ in range(SAMPLES_PER_PIXEL)` loop will silently sum the same ray's color 50 times and look unchanged.
- If colors look correct but unusually dim or washed out, you likely divided by `SAMPLES_PER_PIXEL` twice — once explicitly and once by accident inside `ray_color` or `write_ppm` from leftover Part 1 code. Check the division happens exactly once, in the render loop.
- If the render takes dramatically longer than "noticeably" — multiple minutes rather than under a minute — check that `world` isn't being rebuilt from scratch on every single pixel (e.g., the `world = [...]` list literal accidentally sitting inside the `for j` loop instead of above it).

## What's next

Both spheres right now reflect light identically — same Lambertian model, same fixed light direction, differing only in base color. The next part introduces actual *materials*: a metal sphere that reflects rays like a mirror instead of scattering them diffusely, which means teaching `ray_color` to recurse — tracing a *bounced* ray instead of stopping at the first hit — and that recursion is where the `t_min = 0.001` shadow-acne guard from this part finally earns its keep.

Before you move on: in your own words, why does narrowing `t_max` to `closest_t` inside `hit_world`'s loop — rather than checking all objects against the original interval and comparing afterward — give you correct occlusion automatically? What would a scene with three overlapping spheres render like if you reverted to the original, unnarrowed interval and picked the closest hit only at the end?

## Exercises

1. Add a third sphere to `world` — small, a different color, positioned to one side of the existing red sphere. No other code should need to change; if it does, that's a sign `hit_world` isn't as generalized as it should be.
2. Drop `SAMPLES_PER_PIXEL` to `1` and compare the output side-by-side with `SAMPLES_PER_PIXEL = 50`. At `1`, is the random offset in `get_ray` doing anything visually different from Part 1's fixed pixel-center sampling? Why or why not?
3. The ground sphere's color is hardcoded green. Make it a checkerboard instead, by computing the hit point's `x` and `z` coordinates in `ray_color`, flooring them to integers, and picking one of two colors based on whether their sum is even or odd.
4. `hit_world` currently does a linear scan over every object for every ray. For a scene with thousands of objects this is the actual bottleneck of a ray tracer. Without implementing it, write a short paragraph describing what data structure you'd reach for instead, and why a simple bounding-box check might let you skip most objects without testing each one exactly.
5. Right now `Sphere.hit` returns just a `t` value, forcing `ray_color` to recompute the hit point and normal from scratch via `ray.at(t)` and `obj.center`. Refactor `hit` to return a small record (a `dataclass` or `NamedTuple`) bundling `t`, the hit point, and the normal together, and update `hit_world` and `ray_color` to use it.

## Sources

1. [Ray Tracing in One Weekend](https://raytracing.github.io/books/RayTracingInOneWeekend.html) — source for the `hittable_list` closest-hit-so-far pattern, the `t_min = 0.001` shadow-acne fix, the ground-as-giant-sphere trick, and the pixel-square jitter sampling for antialiasing.
