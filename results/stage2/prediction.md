# Stage 2 prediction (written before any code change)

**Miss studied: Q11**, "a person in a black jacket, green shoes and a high bun bending over a bag on
the floor". The frozen baseline answers V1 at 3.0 s, a person in a dark coat walking. The event is in
V4 from about 26 to 35.4 s.

**Why.** The bending person is about 130 pixels wide in a 1920-pixel frame. Squashed to 224 pixels,
that is about 15 pixels, half of one 32-pixel CLIP patch, and the green shoes are about 3 pixels. Most of
the V4 frame is wall, ceiling and lockers, so the frame's single vector describes a hallway.

**Change.** Also encode overlapping crops of each frame and score a frame by its best view.

**Prediction.**
1. Q11 moves to V4, inside 26-35.4 s.
2. Questions about small static objects (Q06 backpack, Q07 hydrant) improve too.
3. Scene questions (Q01) may get worse, because a crop hides the surroundings.
4. Indexing cost grows roughly with the number of crops. Query time barely changes.
