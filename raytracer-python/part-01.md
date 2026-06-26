# Build a Ray Tracer in Python

A ray tracer answers one question, over and over, for every pixel in an image: if I fire a line from the camera through this pixel, what does it hit first, and what color does that thing turn out to be? Do that a few hundred thousand times and you get a picture. There's no rasterization, no GPU pipeline, no triangle clipping — just vector math and a loop. That simplicity is why ray tracing is the way most people learn 3D rendering from first principles, and why you can build a real one, with shading and shadows, in a single sitting.

By the end of this part you'll have a working ray tracer: a red sphere floating in front of a sky-blue-to-white gradient, lit with Lambertian (matte) shading, rendered to a 400×225 PPM image you can open in any image viewer. No rasterizer, no OpenGL, no dependencies beyond NumPy for vector math.

## What you'll build

A scene with exactly one object — a sphere of radius 0.5 centered at `(0, 0, -1)` — viewed by a camera sitting at the origin looking down the -Z axis. Each pixel becomes a ray; each ray either misses the sphere (and shows a gradient sky) or hits it (and shows a shaded surface color, darker where the surface faces away from an overhead light). The output is a `.ppm` file — a dead-simple uncompressed image format that's just text, perfect for a tutorial because you can `cat` it and read the pixel values yourself.

## Prerequisites

- Python 3.12+ (this tutorial is written and tested against **Python 3.14.6**)
- [NumPy 2.5.0](https://numpy.org/doc/stable/release.html) for vector arithmetic — install with `pip install numpy`
- Comfort with vectors: dot products, normalization, and what it means for two vectors to be "unit length"
- An image viewer that opens `.ppm` files (Preview on macOS handles it natively; GIMP and most Linux image viewers do too)

## A pixel grid that writes a gradient

Before any ray tracing happens, you need to produce *an* image — prove the pipeline works end to end. Start with the dumbest possible image: a gradient where red increases left-to-right and green increases top-to-bottom.

The [PPM format](https://en.wikipedia.org/wiki/Netpbm#File_formats) (specifically "P3", the ASCII variant) is a header of three lines — the magic number `P3`, the width and height, and the maximum color value — followed by one line per pixel of `R G B` values:

```python
# render.py
import numpy as np

IMAGE_WIDTH = 400
IMAGE_HEIGHT = 225

def write_ppm(path: str, pixels: np.ndarray) -> None:
    height, width, _ = pixels.shape
    with open(path, "w") as f:
        f.write(f"P3\n{width} {height}\n255\n")
        for row in pixels:
            for r, g, b in row:
                f.write(f"{int(255.999 * r)} {int(255.999 * g)} {int(255.999 * b)}\n")

if __name__ == "__main__":
    pixels = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3))
    for j in range(IMAGE_HEIGHT):
        for i in range(IMAGE_WIDTH):
            pixels[j, i] = [i / (IMAGE_WIDTH - 1), j / (IMAGE_HEIGHT - 1), 0.25]
    write_ppm("output.ppm", pixels)
    print("Wrote output.ppm")
```

> [!ASIDE]
> Why `255.999` instead of `255`? Floating-point color values land in `[0, 1)`, and truncating with `int()` rounds toward zero. Multiplying by `255.999` instead of `255` means a value of exactly `1.0` still lands on `255` rather than getting clipped a notch early. It's a one-character fix for an off-by-one you'd otherwise chase for ten minutes.

Run it:

```bash
python3 render.py
```

Open `output.ppm` in an image viewer. You should see a smooth gradient — black in the top-left corner, red increasing to the right, green increasing downward, with a constant dim blue tint everywhere. If you see that, the pixel-grid-to-file pipeline works, and everything from here is about deciding what color each pixel *should* be.

## Vectors as the only data structure you need

A ray tracer is built entirely out of vectors: points are vectors, directions are vectors, colors are vectors (three components, `[r, g, b]`), surface normals are vectors. NumPy arrays already support elementwise `+`, `-`, `*`, and scalar multiplication, plus `np.dot` and `np.linalg.norm` — which covers everything a ray tracer needs from a vector type. There's no reason to write a custom `Vec3` class here; that's the kind of abstraction that pays off in C++ (where you don't get broadcasting for free) and adds nothing in Python.

```python
import numpy as np

def unit_vector(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)
```

That's the entire "vector library" this tutorial needs. Everything else — dot products for angles, subtraction for direction, scalar multiplication for moving along a ray — is already on `np.ndarray`.

## A ray, and the gradient sky it sees

A ray is a parametric line: `P(t) = origin + t * direction`, where `t` is a scalar that slides a point along the direction starting from the origin. Increase `t` from `0` to `∞` and you sweep out every point the ray passes through.

```python
class Ray:
    def __init__(self, origin: np.ndarray, direction: np.ndarray):
        self.origin = origin
        self.direction = direction

    def at(self, t: float) -> np.ndarray:
        return self.origin + t * self.direction
```

Now build the camera. The setup follows [Ray Tracing in One Weekend's camera model](https://raytracing.github.io/books/RayTracingInOneWeekend.html#sec:ray-tracing): a camera sits at the origin, and a *viewport* — a rectangle floating one unit in front of it — represents the image plane. The viewport is `2.0` units tall (an arbitrary but conventional choice) and `2.0 * (width / height)` units wide, so pixels stay square instead of stretched.

```python
ASPECT_RATIO = IMAGE_WIDTH / IMAGE_HEIGHT
VIEWPORT_HEIGHT = 2.0
VIEWPORT_WIDTH = VIEWPORT_HEIGHT * ASPECT_RATIO
FOCAL_LENGTH = 1.0

camera_center = np.array([0.0, 0.0, 0.0])
viewport_u = np.array([VIEWPORT_WIDTH, 0.0, 0.0])
viewport_v = np.array([0.0, -VIEWPORT_HEIGHT, 0.0])  # negative: image rows go top-to-bottom
pixel_delta_u = viewport_u / IMAGE_WIDTH
pixel_delta_v = viewport_v / IMAGE_HEIGHT

viewport_upper_left = (
    camera_center - np.array([0, 0, FOCAL_LENGTH]) - viewport_u / 2 - viewport_v / 2
)
pixel00_loc = viewport_upper_left + 0.5 * (pixel_delta_u + pixel_delta_v)
```

> [!HEADS-UP]
> `viewport_v` points in `-Y`, not `+Y`. Image row `0` is the *top* of the image, but in a right-handed coordinate system (which this tutorial uses throughout — +X right, +Y up, -Z into the screen), Y increases upward. Skip the negative sign and your render comes out upside down, which is a uniquely confusing bug because nothing *crashes* — the colors are all correct, just flipped. You'll stare at correct math producing a wrong-looking image.

For pixel `(i, j)`, the ray's direction is the vector from the camera center to that pixel's location on the viewport:

```python
def get_ray(i: int, j: int) -> Ray:
    pixel_center = pixel00_loc + i * pixel_delta_u + j * pixel_delta_v
    direction = pixel_center - camera_center
    return Ray(camera_center, direction)
```

Now color a ray that hits nothing. A common convention — used in Ray Tracing in One Weekend and most introductory ray tracers — is a vertical gradient from white at the horizon to blue at the top, based on how steeply the ray points upward:

```python
def sky_color(ray: Ray) -> np.ndarray:
    unit_direction = unit_vector(ray.direction)
    t = 0.5 * (unit_direction[1] + 1.0)  # remap Y from [-1, 1] to [0, 1]
    white = np.array([1.0, 1.0, 1.0])
    sky_blue = np.array([0.5, 0.7, 1.0])
    return (1.0 - t) * white + t * sky_blue
```

Wire it into the render loop and you have a sky with no objects in it yet:

```python
pixels = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3))
for j in range(IMAGE_HEIGHT):
    for i in range(IMAGE_WIDTH):
        ray = get_ray(i, j)
        pixels[j, i] = sky_color(ray)
write_ppm("output.ppm", pixels)
```

Run it. You should see a smooth gradient from white at the bottom to pale blue at the top — the sky, with nothing in front of it yet.

## What a ray actually hits: ray-sphere intersection

A sphere of radius `r` centered at point `C` is every point `P` satisfying `(P - C) · (P - C) = r²` — the definition of "distance from center equals `r`," squared to avoid a square root. Substitute the ray equation `P(t) = Q + t*d` (origin `Q`, direction `d`) for `P` and expand:

```
(Q + t*d - C) · (Q + t*d - C) = r²
```

which rearranges into a quadratic in `t`:

```
t²(d·d) - 2t(d·(C-Q)) + (C-Q)·(C-Q) - r² = 0
```

That's `at² + bt + c = 0` with `a = d·d`, `b = -2·(d·(C-Q))`, `c = (C-Q)·(C-Q) - r²`. The [quadratic formula](https://raytracing.github.io/books/RayTracingInOneWeekend.html#sec:ray-sphere-intersection) gives `t = (-b ± √(b² - 4ac)) / 2a`. Substituting `h = d·(C-Q)` (so `b = -2h`) simplifies the formula to `t = (h ± √(h² - ac)) / a` — fewer multiplications, same answer.

The discriminant `h² - ac` tells you what kind of intersection you've got, and the sign carries real geometric meaning:

```mermaid
flowchart LR
  D["discriminant h² - ac"] -->|"< 0"| Miss["ray misses sphere entirely"]
  D -->|"= 0"| Tangent["ray grazes sphere at exactly one point"]
  D -->|"> 0"| Hit["ray passes through — two intersection points"]
```

```python
def hit_sphere(center: np.ndarray, radius: float, ray: Ray) -> float:
    oc = center - ray.origin
    a = np.dot(ray.direction, ray.direction)
    h = np.dot(ray.direction, oc)
    c = np.dot(oc, oc) - radius * radius
    discriminant = h * h - a * c
    if discriminant < 0:
        return -1.0
    return (h - np.sqrt(discriminant)) / a
```

`hit_sphere` returns the *smaller* root (`h - √discriminant`), because that's the closer of the two intersection points — the one the camera actually sees. It returns `-1.0` as a sentinel for "no hit." A naive first attempt might try `-b ± √(b² - 4ac) / 2a` directly — type it out and you'll spend a few minutes wondering why the sphere renders mirrored or oversized; the `h`-substitution isn't just an optimization, it's also easier to get right, because there's no `-2` and `4` to lose track of.

Wire it into the render loop, coloring any pixel that hits the sphere solid red:

```python
def ray_color(ray: Ray) -> np.ndarray:
    sphere_center = np.array([0.0, 0.0, -1.0])
    t = hit_sphere(sphere_center, 0.5, ray)
    if t > 0.0:
        return np.array([1.0, 0.0, 0.0])
    return sky_color(ray)
```

> [!PREDICT]
> Before you run this: the sphere sits at `(0, 0, -1)` with radius `0.5`, dead center in front of a camera at the origin looking down -Z. Roughly what fraction of the 400×225 image do you expect the red disc to cover — a sliver, about a quarter, or most of the frame?

**Run this to verify your work so far:**

```bash
python3 render.py
```

Expected output: a flat red circle, roughly centered, against the white-to-blue sky gradient — about a fifth of the frame's width, since the sphere's diameter (`1.0`) is a fraction of the viewport's `3.56`-unit width at that depth.

**Likely errors:**
- If the whole image is red, you probably passed the camera's `direction` un-normalized into a formula that assumes a unit vector somewhere downstream, or you've got the sphere depth and viewport distance confused so the sphere is enormous relative to the frame.
- If nothing changes and you still see only sky, check that `ray_color` (not `sky_color`) is the function called in the render loop — easy to wire the loop to the old function and not notice because both produce *an* image.
- If you see `ZeroDivisionError` or a NumPy warning about division by zero, `a = np.dot(ray.direction, ray.direction)` was zero, which means a ray with no direction reached `hit_sphere` — check `get_ray` isn't producing a zero vector at some pixel.

## Surface normals, and why a flat red circle isn't shading

A flat-colored disc reads as a 2D sticker, not a 3D sphere, because nothing about the color responds to the sphere's curvature. The fix is the **surface normal** — the vector perpendicular to the sphere's surface at the hit point, pointing outward. For a sphere, that's just `(hit_point - center)`, normalized:

```python
def normal_at(hit_point: np.ndarray, center: np.ndarray) -> np.ndarray:
    return unit_vector(hit_point - center)
```

A normal's components are each in `[-1, 1]`, so a cheap and common debug visualization maps them directly to color — remap `[-1, 1]` to `[0, 1]` and the result is a sphere that visibly bulges, even before you write any real lighting:

```python
def ray_color(ray: Ray) -> np.ndarray:
    sphere_center = np.array([0.0, 0.0, -1.0])
    t = hit_sphere(sphere_center, 0.5, ray)
    if t > 0.0:
        normal = normal_at(ray.at(t), sphere_center)
        return 0.5 * (normal + 1.0)  # remap [-1,1] -> [0,1]
    return sky_color(ray)
```

Run it and the flat red disc becomes a shaded, recognizably round surface — reds, greens, and blues blending across it based on which way each point faces. That's the normal vector doing exactly its job: encoding direction as color.

> [!DESIGN-NOTE]
> **Why normalize the normal at all?** For a unit sphere centered at the origin, `hit_point - center` is already unit length by construction — every point on the sphere is exactly `radius` away from `center`. But the moment you support spheres of arbitrary radius (next part adds more than one object to the scene), `hit_point - center` has length `radius`, not `1`. Lighting math — specifically the dot product used in the next section — assumes unit-length normals; skip the normalization and a radius-`2` sphere lights up twice as bright as it should, for reasons that look nothing like "forgot to normalize" when you're staring at the render.

## Lambertian shading: light that depends on the angle you face it

Real matte surfaces — chalk, paper, unpolished stone — scatter light according to **Lambert's cosine law**: a surface facing the light head-on reflects more of it than one facing at a glance, and the falloff is exactly the cosine of the angle between the surface normal and the direction to the light. The dot product of two unit vectors *is* the cosine of the angle between them, which is the entire reason normals are worth normalizing — `dot(normal, light_direction)` hands you Lambert's law for free, no trigonometry required.

```python
def ray_color(ray: Ray) -> np.ndarray:
    sphere_center = np.array([0.0, 0.0, -1.0])
    t = hit_sphere(sphere_center, 0.5, ray)
    if t > 0.0:
        normal = normal_at(ray.at(t), sphere_center)
        light_direction = unit_vector(np.array([-1.0, 1.0, 1.0]))
        intensity = max(0.0, np.dot(normal, light_direction))
        base_color = np.array([0.9, 0.2, 0.2])
        ambient = 0.1
        return base_color * (ambient + (1.0 - ambient) * intensity)
    return sky_color(ray)
```

A few things worth noticing in that `intensity` line: `max(0.0, ...)` clamps negative dot products to zero, because a negative cosine means the surface faces *away* from the light — it should get no direct light at all, not "negative light." And the `ambient` term keeps the far side of the sphere from going pure black; without it, the unlit hemisphere would have zero information in it at all, which looks more like a rendering bug than a shadow.

Run it, and the sphere should now look genuinely three-dimensional: bright on the upper-left (where `light_direction` points), darkening smoothly around the curve, with a dim ambient floor on the far side rather than pure black.

## Checkpoint

> [!PREDICT]
> Before you run this: if you move the light to `[1.0, 1.0, 1.0]` (flipping just the X component), which side of the sphere — left or right — should now appear brightest?

**Run this to verify your work so far:**

```bash
python3 render.py
```

Expected output: a shaded red sphere over a white-to-blue sky gradient, brightest toward the upper-left, with a dim but non-black far side, written to `output.ppm` as a 400×225 image.

**Likely errors:**
- If the sphere looks flat-shaded again (a hard edge between lit and unlit, no smooth gradient), `intensity` was probably computed without clamping with `max(0.0, ...)`, so negative values are bleeding through and getting clipped oddly at the `write_ppm` stage instead of smoothly at zero.
- If you see a `ValueError` about shapes not matching during the `pixels[j, i] = ...` assignment, double check `ray_color` always returns a 3-element array on every code path — a stray scalar return (forgetting to wrap a value in `np.array([...])`) is the usual cause.
- If the whole sphere is uniformly bright or uniformly dim with no gradient at all, `normal` likely isn't actually varying across the sphere — check that `ray.at(t)` is being passed the *intersection point*, not the ray's origin, into `normal_at`.

## What's next

Right now there's exactly one object, lit by exactly one light, with no shadows and no reflections — the next part adds a ground plane (a very large sphere underneath everything, which turns out to be the simplest way to fake a "floor"), generalizes `hit_sphere` to a list of arbitrary objects, and adds antialiasing by averaging multiple samples per pixel so edges stop looking jagged.

Before you move on: in your own words, why does normalizing the surface normal matter for the lighting math specifically — what would go visibly wrong on a sphere of radius `3` if you skipped it? Write the answer that would satisfy a colleague who's skeptical you actually understand the dot product, not just that you copied the formula correctly.

## Exercises

1. Change the sphere's radius to `1.5` and reposition it so it still fits in frame. Confirm your lighting still looks correct — if it gets too bright or too dark, you've found the normalization bug described in the design note above.
2. Add a second, smaller sphere to the scene by duplicating the `hit_sphere` / `ray_color` logic for two spheres and picking whichever one the ray hits *first* (smallest valid `t`). This is the seed of the generalized hit-list the next part formalizes.
3. Replace the hardcoded `light_direction` with a value read from `sys.argv`, so you can re-light the scene from the command line without editing code.
4. The current ambient term is a flat `0.1` added everywhere. Try making it color-tinted (e.g., a faint blue ambient instead of gray) and see how it changes the look of the unlit hemisphere.
5. Right now `hit_sphere` returns `-1.0` to mean "no hit" — a sentinel value mixed into the same type as a valid answer. Refactor it to return `None` instead, and update `ray_color` accordingly. Which approach would you trust more in a codebase you didn't write yourself?

## Sources

1. [Ray Tracing in One Weekend](https://raytracing.github.io/books/RayTracingInOneWeekend.html) — the canonical source for the camera/viewport model, the `h`-simplified ray-sphere quadratic, and the PPM-based output pipeline this part follows closely.
2. [NumPy 2.5 release notes](https://numpy.org/doc/stable/release.html) — confirms the NumPy version this tutorial targets and its Python 3.12+ requirement.
3. [Netpbm file formats](https://en.wikipedia.org/wiki/Netpbm#File_formats) — reference for the P3 ASCII PPM header format used for image output.
