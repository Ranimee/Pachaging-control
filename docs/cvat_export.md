# Export annotations from CVAT

Export the CVAT task as **Ultralytics YOLO Oriented Bounding Boxes**:

1. If the annotation editor has unsaved changes, click **Save**.
2. In CVAT, go to **Tasks** and open the labeling task (`sleeves-ksk labeling`).
3. On the task page, click **Actions → Export task dataset**.
4. In the format dropdown, select **Ultralytics YOLO Oriented Bounding Boxes 1.0**.
5. Turn on **Save images** to include the video frames. If your CVAT Online plan disables the switch, export the labels with Save images off and use an earlier export that already contains the matching frame images.
6. Enter an archive name and click **OK**.
7. Open **Requests**. When the export shows *Finished*, open its menu and click **Download**.
8. Save the ZIP in `data/exports/`, under the file name the experiment file refers to (see [data/README.md](../data/README.md)).

## Quick check

Open a non-empty `.txt` file in the ZIP's `labels` folder. Each box row should have nine values: one class ID and eight coordinates for the four corners.

## CVAT references

- https://docs.cvat.ai/docs/dataset_management/export-datasets/
- https://docs.cvat.ai/docs/workspace/requests-page/
- https://docs.cvat.ai/docs/dataset_management/formats/format-yolo-ultralytics/
