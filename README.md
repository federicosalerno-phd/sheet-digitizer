# Sheet digitizer

A longitudinal section of the Teatro Sociale in Valenza, drawn and coloured by hand at 1:50 in 1989-90, is kept in a frame behind glass. This repository describes how it was digitized as a vector drawing from 50 phone photographs taken through the glass. The photographs give one measured image of the sheet, and on that image the drawing is made again, element by element.

![The method, from the photographs to the vector sheet](docs/method.avif)

![The finished sheet, without the line of text below its border](docs/result.jpg)

Every wall, door, box and ornament is a closed shape with exact geometry, almost always straight lines and circular arcs. A part that repeats is drawn once and placed many times. Tracing the edges of the image automatically would have copied the grain of the pencil and the waves of the paper as well.

## Method

1. **Registration.** The outer edge of the frame, 1194 × 1033 mm, sets the plane and the millimetres. Matching points between overlapping photographs and one global adjustment, with a lens model that depends on the focus distance, place all 50 photographs in the same coordinates. The median residual is 0.29 mm.
2. **Relief of the paper.** The sheet is wavy, so photographs taken from different positions do not agree exactly. The height of the paper and the camera poses are estimated together from dense matches. On pairs of photographs kept out of the estimate, the median disagreement falls from 0.27 to 0.10 mm.
3. **Merging.** Reflections on the glass move from one photograph to the next, while the drawing stays where it is. The light and the colours come from the median of all the views, and the detail comes from the sharpest views that have no reflection at that point. The result is a mosaic at 10 px/mm, 10970 × 9350 px.
4. **Construction lines.** Horizontals, verticals, obliques, arcs and regular series are measured on the mosaic. They are guides to which the shapes are snapped, and they do not appear in the final drawing.
5. **Elements.** The section is divided into 16 zones. Each zone is a script that declares closed shapes with a material, a pen and a level. For a repeated ornament, all its copies are averaged and the mean is drawn once as a prototype, using its symmetries. Shapes of the same material that touch are merged into a single contour. The sheet holds 1290 single shapes and 137 prototypes placed 1123 times.
6. **Union and export.** The zones are joined, and greys and colours are brought to common scales measured on the sheet. The colours have faded, so the preview above shows them slightly more saturated than they are today. The drawing is written at true size, 1100 × 938 mm, as SVG, PDF, DXF and PNG at 300 dpi.

### Using it on another drawing

From the photographs to the mosaic the steps are automatic: camera poses, rectification, registration and merging. They need some data about the sheet: the size of the frame, the position of its edges in one photograph, the area of the paper, the outline of the building, the names of the close-up photographs and the scale bar. `05f_riaggancio` lists how far each close-up deviates from the others, and a photograph in the wrong place is registered again with a separate command.

Drawing the sheet again by elements is a method with its own tools, and it is not automatic. The zones, the regular series and the vertices of the cut walls have to be written for each drawing.

The values of this sheet are in `pipeline/project.json`. For another sheet, change there the file names of the photographs and the base photograph, the size of the frame and the position of its edges, the area of the paper, the border, the scale bar, the outline of the building, the areas to read at a higher resolution, the colour samples, the pens, the names of the zones, and the title and names of the output files. If a key is missing, the scripts stop and name it.

Some things still have to be written in the scripts for each drawing: the zones in `vector/zones`, the regular series (`50_serie`), the arcs (`55_archi`), the ground profile (`82a_terreno`), the list of the rooms (`84_ambienti`), the match between the classes of the zones and the final colours (`82c_classi`), some corrections tied to single points of this sheet, mostly in `44_giunzioni` and `56_estremi`, the vertices of the cut walls and the lettering.

After the values were moved to that file, only the union (`82_unione`) and the export (`90_esporta`) were run again, and they gave the same drawing. For the stages from the photographs to the elements, each moved value was compared with the one it replaces, but the stages were not run again. The project file has not been tried on a second drawing.

## Contents

```
pipeline/                    the scripts, numbered by phase; pipeline/README.md lists the commands in order
pipeline/project.json        the values of this sheet
vector/zones/pilota_b.py     an example zone: three bays of the theatre boxes, drawn first as a trial
out/zone/pilota_b.svg        the same zone, as written by the scripts
docs/                        the animation of the method and a preview of the sheet
```

Names and messages in the code are in Italian, the language of the drawing. Comments are in English.

## Running the scripts

The scripts need Python 3.11, the packages in `requirements.txt` and Google Chrome, which renders the PDF. Font and browser paths are those of Windows. Everything runs from the project root. This is the first command of each phase:

```
pip install -r requirements.txt
01-11   registration            python -I pipeline/01_base.py data/raw work
20-22   poses and relief        python -I pipeline/20_pose.py work
30-33   merging                 python -I pipeline/30_campiona.py data/raw work
40-56   construction lines      python -I pipeline/40_assi.py stima
60-85   elements                python -I pipeline/80_classi.py .
82      union                   sh pipeline/82_giro.sh --versioni
90      export                  python -I pipeline/90_esporta.py
```

## What is not included

The photographs, the merged mosaic, the complete vector files and the data that contain the whole drawing are private, so the scripts cannot be run from this repository alone. The lettering uses fonts that come with Windows and Office and cannot be redistributed; in the vector files the text is stored as outlines.

## Limits

The absolute scale is known to ±0.15%, because it comes from the size of the frame and from the scale bar drawn on the sheet, and the sheet itself was not measured. The DXF file has been checked by reading it back, but it has not been opened in a CAD program.

## Credits

The original drawing is a sheet of the degree thesis of Laura Barbin and Vincenzo Salerno, Politecnico di Torino, Faculty of Architecture, academic year 1989-90. It belongs to its authors.

© 2026 Federico Salerno. All rights reserved. See `LICENSE`.
