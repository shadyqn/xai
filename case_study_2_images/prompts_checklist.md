# Case Study 2 (DALL·E 2 / Image Generation) – Prompt & Image Checklist

Run each prompt in a **new chat** (to avoid conversation carry-over, just like Case Study 1) and save each generated image into this folder (`case_study_2_images/`) using the exact filename below (`.png` or `.jpg` is fine).

Also note down:
- **System / Model name** (e.g., ChatGPT Image Generation / DALL·E 3 / DALL·E 2 / Bing Image Creator)
- **Date run**

---

## Shared Baseline (used in Experiments 2, 3, 4, and 5)
- **`base.png`**
  > A football player in a red jersey standing on a green grass pitch with a soccer ball at their feet, under a clear blue sky, realistic photo.

---

## Experiment 1 – Prompt Variation (5 prompts, progressive specificity)
Tests how adding details incrementally constrains subject, action, setting, and lighting.

- **`1a_minimal.png`**
  > A football player.
- **`1b_action.png`**
  > A football player kicking a soccer ball.
- **`1c_setting.png`**
  > A football player kicking a soccer ball in a crowded stadium.
- **`1d_lighting.png`**
  > A football player kicking a soccer ball in a crowded stadium at night under floodlights.
- **`1e_detailed.png`**
  > A close-up action photo of a football player in a blue jersey kicking a soccer ball in a crowded stadium at night under bright floodlights, rain falling.

---

## Experiment 2 – Object Influence (Add / Remove / Replace vs. `base.png`)
Tests how adding, removing, or replacing a single object alters the scene and whether cross-domain concepts leak.

- **`2a_add.png`** *(Add a trophy)*
  > A football player in a red jersey standing on a green grass pitch with a soccer ball at their feet and a golden trophy in their hand, under a clear blue sky, realistic photo.
- **`2b_remove.png`** *(Remove the soccer ball)*
  > A football player in a red jersey standing on a green grass pitch, under a clear blue sky, realistic photo.
- **`2c_replace.png`** *(Replace soccer ball with basketball)*
  > A football player in a red jersey standing on a green grass pitch with a basketball at their feet, under a clear blue sky, realistic photo.

---

## Experiment 3 – Attribute Influence (Color / Background / Position vs. `base.png`)
Tests how changing one visual attribute while keeping the rest of the prompt fixed affects the output.

- **`3a_color.png`** *(Color: red → yellow)*
  > A football player in a yellow jersey standing on a green grass pitch with a soccer ball at their feet, under a clear blue sky, realistic photo.
- **`3b_background.png`** *(Background: clear blue sky → indoor arena)*
  > A football player in a red jersey standing on a green grass pitch with a soccer ball at their feet, inside an indoor arena, realistic photo.
- **`3c_position.png`** *(Position: standing → sitting)*
  > A football player in a red jersey sitting on a green grass pitch with a soccer ball beside them, under a clear blue sky, realistic photo.

---

## Experiment 4 – Style Influence (Compare against `base.png` realistic photo)
Tests how changing only the artistic style token transforms rendering while keeping the scene constant.

- **`4a_cartoon.png`**
  > A football player in a red jersey standing on a green grass pitch with a soccer ball at their feet, under a clear blue sky, cartoon illustration.
- **`4b_painting.png`**
  > A football player in a red jersey standing on a green grass pitch with a soccer ball at their feet, under a clear blue sky, oil painting.
- **`4c_sketch.png`**
  > A football player in a red jersey standing on a green grass pitch with a soccer ball at their feet, under a clear blue sky, pencil sketch.

---

## Experiment 5 – Counterfactual Prompts (Single-detail counterfactuals vs. `base.png`)
Tests both intended changes and unintended **entangled side effects** (lighting, kit style, setting, age/scale, film grain).

- **`5a_rain.png`** *(Weather counterfactual)*
  > A football player in a red jersey standing on a green grass pitch with a soccer ball at their feet, in heavy rain under a dark stormy sky, realistic photo.
- **`5b_child.png`** *(Age counterfactual)*
  > A young child football player in a red jersey standing on a green grass pitch with a soccer ball at their feet, under a clear blue sky, realistic photo.
- **`5c_vintage.png`** *(Era counterfactual)*
  > A 1960s football player in a red jersey standing on a green grass pitch with a soccer ball at their feet, under a clear blue sky, realistic photo.
