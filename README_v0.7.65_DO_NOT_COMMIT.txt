v0.7.65 - gold/silver/copper pilot on the Crafting tab. Unzip over the repo root and push. Do not commit this README.
(Needs v0.7.62 - v0.7.64 pushed first.)

Changed: app.py (Crafting tab tables only), lib.py (new gold cell format; losses fixed), tests, docs/DATA_CONTRACT.md
Nothing to run on GitHub.

To test: Crafting tab, click the headers "Profit, typical", "Cost to craft, typical" and "Profit now" (twice each, for both directions).
The order should follow the gold amount, with losses at the bottom of a high-to-low sort. Also open a recipe and sort its reagent table.
