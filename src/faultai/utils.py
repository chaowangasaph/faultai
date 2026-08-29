from PIL import ImageDraw

FAULT_LABELS = {
    "bird nest": "Bird Nest",
    "bird_nest": "Bird Nest",
    "broken insulator": "Broken Insulator",
    "flashover damage": "Flashover Damage",
    "lashover damage": "Flashover Damage",
    "insulator": "Insulator",
    "railpole": "Railpole",
}

DEFECT_TYPES = {
    "broken insulator",
    "flashover damage",
    "lashover damage",
    "bird nest",
    "bird_nest",
}
NORMAL_TYPES = {"truck", "track", "railpole", "insulator"}


def translate_fault(fault_type):
    """Return a formatted display label for a raw model class name."""
    return FAULT_LABELS.get(fault_type.lower(), fault_type)


def is_defect(fault_type):
    return fault_type.lower() in DEFECT_TYPES


def select_target(detections):
    """Prefer a bird-nest detection, otherwise return the highest-confidence one."""
    for d in detections:
        if d["fault_type"].lower() in ("bird nest", "bird_nest"):
            return d
    return max(detections, key=lambda x: x["confidence"])


def draw_bbox(image, detections):
    """Draw red bounding boxes with the display label and confidence on the image."""
    draw = ImageDraw.Draw(image)
    for det in detections:
        bbox = det["bbox"]
        label = f"{det['fault_type_cn']} {det['confidence']}"
        draw.rectangle(bbox, outline="red", width=3)
        draw.text((bbox[0], bbox[1] - 10), label, fill="red")
    return image


def build_defect_prompt(result, rag_context):
    """Build the LLM prompt for a confirmed defect using retrieved RAG context."""
    context = "\n".join(rag_context)

    return f"""
Detection Result:
Type: {result['fault_type_cn']}
Confidence: {result['confidence']}

Expert Experience:
{context}

Please output:
1. Cause
2. Maintenance recommendation
3. Risk level
"""


def build_fault_prompt(result):
    """Build a standalone LLM prompt from a single detection result."""
    return f"""
You are an industrial equipment maintenance expert.

Known detection results:
Fault type: {result['fault_type']}
Confidence: {result['confidence']}

Requirements:
- Answer based only on the known information
- If there is insufficient information, state "cannot determine"
- Do not fabricate unknown causes, and stop after outputting the risk level
- Stop immediately after giving the risk level

Please output:
1. Cause
2. Maintenance recommendation
3. Risk level
"""
