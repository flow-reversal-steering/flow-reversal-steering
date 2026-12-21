from PIL import Image, ImageDraw, ImageFont
import os
from attr import has
import numpy as np
from tqdm import tqdm
from google import genai
from google.genai import types
import textwrap
import ast
from pydantic import BaseModel, Field, create_model
from typing import Literal, List, Tuple, Optional
import robosuite.utils.camera_utils as camera_utils


def get_annotation_prompt(image_annotations):
    if image_annotations == "directions":
        return "The forward, right, and up directions from the perspective of the static camera are annotated with red, green, and blue lines extending from the end-effector position.\n"
    elif image_annotations == "table_point":
        return "The point between the fingers is annotated with a red dot. " + \
            "The point on the table directly below the gripper is also annotated with a green dot. This can help judge depth and when the gripper is directly above an object.\n"
    elif image_annotations is None:
        return ""
    else:
        raise ValueError(f"Unknown image_annotations value: {image_annotations}")


def planar_prompts(language, pixel_coords, image_annotations="directions", has_reasoning=True, has_relevant_objects=True):

    # Note that Gemini outputs pixel coordinates in (row, column) format which corresponds to (y, x) in Cartesian coordinates, so we need to swap x and y.
    x_norm, y_norm = pixel_coords[0] / 256., pixel_coords[1] / 256. 
    prompt = f"""
The robot is performing the following task: "{language}."
The robot gripper is at [{int(y_norm * 1000)}, {int(x_norm * 1000)}] in the static camera view.

I am providing the static camera view from the robot at the current timestep.
"""
    
    prompt += get_annotation_prompt(image_annotations)
    
    prompt += f"""
Based on this image, what should the robot's next motion or behavior be? 
The robot can do two things: 
- `move` = coarse planar motion; specify one of: forward, backward, left, or right.
- `manipulate` = vertical and fine-grained motions.

Use `manipulate` to make grasps, place objects, or move the gripper vertically. This is good if the robot is close to the relevant object.
Use `move` only if navigation via coarse planar motion is needed (SUBSTANTIAL non-vertical movement). This can also be useful for pushing or pulling articulated drawers or doors.
When moving, give the most important disambiguating direction, e.g.,:
- if the target object is slightly in front of the gripper and mostly to the right, the most important direction is right.
- if both the target object and many distractor objects are mostly to the left but the target object is the only one in the foreground, then the most important direction is forward.

Forward means closer to the static camera (the foreground), backward means away from the static camera (the background).
Left and right are relative to the static camera's perspective.

Answer with the direction corresponding to how the robot should immediately move to solve the task.
If the task has multiple steps, do those steps in order, and provide the direction for the immediate next step ONLY.
"""
    

    if has_relevant_objects:
        prompt += "First, list all relevant objects and their pixel coordinates in the image. "
    if has_reasoning:
        prompt += """
Provide a one sentence reasoning of what the robot's immediate subtask is and where relevant objects are located, e.g.,
- The drawer on the left is not yet open and the gripper is far from it, so the robot should move to approach the handle.
- The gripper is close to the handle but the drawer on the right is not open, so the robot should pull it open by moving away from the drawer.
- The ketchup bottle is on the right side of the table and the gripper is far from it, so the robot should move to grasp it.
- The tomato sauce can is grasped by the gripper and the left cabinet's top drawer is open, so the robot must move above the drawer to prepare to place it.
- The gripper is holding the milk, so it should move to the tray on the left.
- The chocolate pudding is inside the drawer on the right and the gripper is above it, so the robot should move to the handle to push the drawer closed.
- The middle black bowl is still on the right side of the table between the two other bowls and the gripper is above it, so it should position for a grasp.
- The book is grasped and far from the shelf in the back, the robot must move up to clear it before placing.
Hint: The ketchup is in a bottle while the tomato sauce is in a can. The chocolate pudding is in a brown box.
"""

    prompt += "The output is a json with fields:\n"
    if has_relevant_objects:
        prompt += "- 'relevant_objects' which is a list of relevant objects, along with their pixel coordinates [row, column] in the static camera view. Exclude the gripper.\n"
    if has_reasoning:
        prompt += "- 'reasoning' for the one sentence reasoning. Be sure to mention all relevant objects for the subtask and their spatial relationships.\n"
    prompt += "- 'motion' for the direction, which should be one of [forward, backward, left, right, manipulate].\n"

    return prompt

def planar_and_up_prompts(language, pixel_coords, image_annotations="directions", has_reasoning=True, has_relevant_objects=True):

    # Note that Gemini outputs pixel coordinates in (row, column) format which corresponds to (y, x) in Cartesian coordinates, so we need to swap x and y.
    x_norm, y_norm = pixel_coords[0] / 256., pixel_coords[1] / 256. 
    prompt = f"""
The robot is performing the following task: "{language}."
The robot gripper is at [{int(y_norm * 1000)}, {int(x_norm * 1000)}] in the static camera view.

I am providing the static camera view from the robot at the current timestep.
"""
    
    prompt += get_annotation_prompt(image_annotations)

    prompt += f"""
Based on this image, what should the robot's next motion or behavior be? 
The robot can do two things: 
- `move` = coarse motion: forward, backward, left, right, or up.
- `manipulate` = fine-grained motions.

Use `manipulate` to make grasps, place objects, manipulate knobs or handles. This is good if the robot is close to or above the relevant object.
Use `move` only if navigation via coarse motion is needed (SUBSTANTIAL movement). This can also be useful for pushing or pulling articulated drawers or doors.
When moving, give the most important disambiguating direction, e.g.,:
- if the target object is slightly in front of the gripper and mostly to the right, the most important direction is right.
- if both the target object and many distractor objects are mostly to the left but the target object is the only one in the foreground, then the most important direction is forward.

Forward means closer to the static camera (the foreground), backward means away from the static camera (the background).
Left and right are relative to the static camera's perspective.
Up means moving away from the table.

Answer with the direction corresponding to how the robot should immediately move to solve the task.
If the task has multiple steps, do those steps in order, and provide the direction for the immediate next step ONLY.
"""
    if has_relevant_objects:
        prompt += "First, list all relevant objects and their pixel coordinates in the image. "
    if has_reasoning:
        prompt += """
Provide a one sentence reasoning of what the robot's immediate subtask is and where relevant objects are located, e.g.,
- The drawer on the left is not yet open and the gripper is far from it, so the robot should move to approach the handle.
- The gripper is close to the handle but the drawer on the right is not open, so the robot should pull it open by moving away from the drawer.
- The ketchup bottle is on the right side of the table and the gripper is far from it, so the robot should move to grasp it.
- The tomato sauce can is grasped by the gripper and the left cabinet's top drawer is open, so the robot must move above the drawer to prepare to place it.
- The gripper is holding the milk, so it should move to the tray on the left.
- The chocolate pudding is inside the drawer on the right and the gripper is above it, so the robot should move to the handle to push the drawer closed.
- The middle black bowl is still on the right side of the table between the two other bowls and the gripper is above it, so it should position for a grasp.
- The book is grasped and far from the shelf in the back, the robot must move up to clear it before placing.

Hints: 
- The ketchup is in a bottle while the tomato sauce is in a can. The chocolate pudding is in a brown box.
- The robot can push or pull drawers and doors open or closed without fully grasping the handle. In this case, it is important to move next to the handle before manipulating.
- The language will give a hint on the most important direction:
    - If the task involves the front bowl, the most important direction is forward. If it's the back bowl, the most important direction is backward.
    - This is not always the case though! E.g., the middle bowl may be right of the robot gripper even if it's in the middle, so the most important direction is right, not forward.
"""

    prompt += "The output is a json with fields:\n"
    if has_relevant_objects:
        prompt += "- 'relevant_objects' which is a list of relevant objects, along with their pixel coordinates [row, column] in the static camera view. Exclude the gripper.\n"
    if has_reasoning:
        prompt += "- 'reasoning' for the one sentence reasoning. Be sure to mention all relevant objects for the subtask and their spatial relationships.\n"
    prompt += "- 'motion' for the direction, which should be one of [forward, backward, left, right, up, manipulate].\n"

    return prompt

def planar_and_up_prompts_with_direction_hints(language, pixel_coords, image_annotations="directions", has_reasoning=True, has_relevant_objects=True):

    # Note that Gemini outputs pixel coordinates in (row, column) format which corresponds to (y, x) in Cartesian coordinates, so we need to swap x and y.
    x_norm, y_norm = pixel_coords[0] / 256., pixel_coords[1] / 256. 
    prompt = f"""
The robot is performing the following task: "{language}."
The robot gripper is at [{int(y_norm * 1000)}, {int(x_norm * 1000)}] in the static camera view.

I am providing the static camera view from the robot at the current timestep.
"""
    
    prompt += get_annotation_prompt(image_annotations)

    prompt += f"""
Based on this image, what should the robot's next motion or behavior be? 
The robot can do two things: 
- `move` = coarse motion: forward, backward, left, right, or up.
- `manipulate` = fine-grained motions.

Use `manipulate` to make grasps, place objects, manipulate knobs or handles. This is good if the robot is close to or above the relevant object.
Use `move` only if navigation via coarse motion is needed (SUBSTANTIAL movement). This can also be useful for pushing or pulling articulated drawers or doors.
When moving, give the most important disambiguating direction, e.g.,:
- if the target object is slightly in front of the gripper and mostly to the right, the most important direction is right.
- if both the target object and many distractor objects are mostly to the left but the target object is the only one in the foreground, then the most important direction is forward.

Forward means closer to the static camera (the foreground), backward means away from the static camera (the background).
Left and right are relative to the static camera's perspective.
Up means moving away from the table.

Answer with the direction corresponding to how the robot should immediately move to solve the task.
If the task has multiple steps, do those steps in order, and provide the direction for the immediate next step ONLY.
"""
    if has_relevant_objects:
        prompt += "First, list all relevant objects and their pixel coordinates in the image. "
    if has_reasoning:
        prompt += """
Provide a one sentence reasoning of what the robot's immediate subtask is and where relevant objects are located, e.g.,
- The drawer on the left is not yet open and the gripper is far from it, so the robot should move to approach the handle.
- The gripper is close to the handle but the drawer on the right is not open, so the robot should pull it open by moving away from the drawer.
- The ketchup bottle is near the back left of the table and the gripper is far from it, so the robot should move backward to grasp it.
- The gripper is holding the milk, so it should move above the tray on the left.
- The chocolate pudding is inside the drawer on the right and the gripper is above it, so the robot should move to the handle to push the drawer closed.
- The middle black bowl is still on the right side of the table between the two other bowls and the gripper is above it, so it should position for a grasp.
- The salad dressing is grasped and far from basket on the right, the robot must move up to clear the basket's walls before placing.
- The bowl is on top of the cabinet on the left, so the robot needs to move significant up before it can grasp.
- The stove knob is behind the stove, so to turn it off, it needs to move back.

Hints: 
- The ketchup is in a bottle while the tomato sauce is in a can. The chocolate pudding is in a brown box. The cookies are in a yellow, white, and red box.
- The robot can push or pull drawers and doors open or closed without fully grasping the handle. In this case, it is important to move next to the handle before manipulating.
- The language will give a hint on the most important direction:
    - If the task involves the front bowl, the most important direction is forward. If it's the back bowl, the most important direction is backward.
    - This is not always the case though! E.g., the middle bowl may be right of the robot gripper even if it's in the middle, so the most important direction is right, not forward.
- Moving up or backwards is very important in certain situations:
    - Moving up is especially important for when the target object is high up on top of an object or when the robot needs to clear an obstacle (e.g., when putting something in a high drawer).
    - Moving backwards is especially important when objects are closer to the background, since moving forward can obstruct the view of the target object and make it harder to find and grasp. 
"""

    prompt += "The output is a json with fields:\n"
    if has_relevant_objects:
        prompt += "- 'relevant_objects' which is a list of relevant objects, along with their pixel coordinates [row, column] in the static camera view. Exclude the gripper.\n"
    if has_reasoning:
        prompt += "- 'reasoning' for the one sentence reasoning. Be sure to mention all relevant objects for the subtask and their spatial relationships.\n"
    prompt += "- 'motion' for the direction, which should be one of [forward, backward, left, right, up, manipulate].\n"

    return prompt

def cardinal_prompts_with_direction_hints(language, pixel_coords, image_annotations="directions", has_reasoning=True, has_relevant_objects=True):

    # Note that Gemini outputs pixel coordinates in (row, column) format which corresponds to (y, x) in Cartesian coordinates, so we need to swap x and y.
    x_norm, y_norm = pixel_coords[0] / 256., pixel_coords[1] / 256. 
    prompt = f"""
The robot is performing the following task: "{language}."
The robot gripper is at [{int(y_norm * 1000)}, {int(x_norm * 1000)}] in the static camera view.

I am providing the static camera view from the robot at the current timestep.
"""

    prompt += get_annotation_prompt(image_annotations)

    prompt += f"""
Based on this image, what should the robot's next motion or behavior be? 
The robot can do two things: 
- `move` = coarse motion: forward, backward, left, right, up, or down.
- `manipulate` = fine-grained motions.

Use `manipulate` to make grasps, place objects, manipulate knobs or handles. This is good if the robot is close to or above the relevant object.
Use `move` only if navigation via coarse motion is needed (SUBSTANTIAL movement). This can also be useful for pushing or pulling articulated drawers or doors.
When moving, give the most important disambiguating direction, e.g.,:
- if the target object is slightly in front of the gripper and mostly to the right, the most important direction is right.
- if both the target object and many distractor objects are mostly to the left but the target object is the only one in the foreground, then the most important direction is forward.

Forward means closer to the static camera (the foreground), backward means away from the static camera (the background).
Left and right are relative to the static camera's perspective.
Up means moving away from the table, down means moving towards the table.

Answer with the direction corresponding to how the robot should immediately move to solve the task.
If the task has multiple steps, do those steps in order, and provide the direction for the immediate next step ONLY.
"""
    if has_relevant_objects:
        prompt += "First, list all relevant objects and their pixel coordinates in the image. "
    if has_reasoning:
        prompt += """
Provide a one sentence reasoning of what the robot's immediate subtask is and where relevant objects are located, e.g.,
- The drawer on the left is not yet open and the gripper is far from it, so the robot should move to approach the handle.
- The gripper is close to the handle but the drawer on the right is not open, so the robot should pull it open by moving away from the drawer.
- The ketchup bottle is near the back left of the table and the gripper is far from it, so the robot should move backward to grasp it.
- The gripper is holding the milk, so it should move above the tray on the left.
- The chocolate pudding is inside the drawer on the right and the gripper is above it, so the robot should move to the handle to push the drawer closed.
- The middle black bowl is still on the right side of the table between the two other bowls and the gripper is above it, so it should position for a grasp.
- The salad dressing is grasped and far from basket on the right, the robot must move up to clear the basket's walls before placing.
- The bowl is on top of the cabinet on the left, so the robot needs to move significant up before it can grasp.
- The stove knob is behind the stove, so to turn it off, it needs to move back.

Hints: 
- The ketchup is in a bottle while the tomato sauce is in a can. The chocolate pudding is in a brown box. The cookies are in a yellow, white, and red box. The ramekin is grey.
- The robot can push or pull drawers and doors open or closed without fully grasping the handle. In this case, it is important to move next to the handle before manipulating.
- Opening drawers tend to require moving in the opposite direction, toward the drawer cabinet: if the drawer cabinet is on the left, the robot must pull right. To close it, the robot must move toward the main drawer cabinet.
- The language will give a hint on the most important direction:
    - If the task involves the front bowl, the most important direction is forward. If it's the back bowl, the most important direction is backward.
    - This is not always the case though! E.g., the middle bowl may be right of the robot gripper even if it's in the middle, so the most important direction is right, not forward.
- Moving up, down, or backwards is very important in certain situations:
    - Moving up is especially important for when the target object is high up on top of an object or when the robot needs to clear an obstacle (e.g., when putting something in a high drawer).
    - If the gripper is too low to grasp, it should move up first before manipulating, as it may otherwise collide with the object.
    - If the gripper is too high above the object, it may also need to move down first to grasp, especially for small objects that are easy to miss.
    - Moving backwards is especially important when objects are closer to the background, since moving forward can obstruct the view of the target object and make it harder to find and grasp. 
"""

    prompt += "The output is a json with fields:\n"
    if has_relevant_objects:
        prompt += "- 'relevant_objects' which is a list of relevant objects, along with their pixel coordinates [row, column] in the static camera view. Exclude the gripper.\n"
    if has_reasoning:
        prompt += "- 'reasoning' for the one sentence reasoning. Be sure to mention all relevant objects for the subtask and their spatial relationships.\n"
    prompt += "- 'motion' for the direction, which should be one of [forward, backward, left, right, up, down, manipulate].\n"

    return prompt

def compass_prompts_with_direction_hints(language, pixel_coords, image_annotations="directions", has_reasoning=True, has_relevant_objects=True):

    # Note that Gemini outputs pixel coordinates in (row, column) format which corresponds to (y, x) in Cartesian coordinates, so we need to swap x and y.
    x_norm, y_norm = pixel_coords[0] / 256., pixel_coords[1] / 256. 
    prompt = f"""
The robot is performing the following task: "{language}."
The robot gripper is at [{int(y_norm * 1000)}, {int(x_norm * 1000)}] in the static camera view.

I am providing the static camera view from the robot at the current timestep.
"""

    prompt += get_annotation_prompt(image_annotations)

    prompt += f"""
Based on this image, what should the robot's next motion or behavior be? 
The robot can do two things: 
- `move` = coarse motion: forward, backward, left, right, up, down, or a combination of any two.
- `manipulate` = fine-grained motions.

Use `manipulate` to make grasps, place objects, manipulate knobs or handles. This is good if the robot is close to or above the relevant object.
Use `move` only if navigation via coarse motion is needed (SUBSTANTIAL movement). This can also be useful for pushing or pulling articulated drawers or doors.
When moving, give the most important disambiguating direction, e.g.,:
- if the target object is slightly in front of the gripper and mostly to the right, the most important direction is right.
- if both the target object and many distractor objects are mostly to the left but the target object is the only one in the foreground, then the most important direction is forward.

Forward means closer to the static camera (the foreground), backward means away from the static camera (the background).
Left and right are relative to the static camera's perspective.
Up means moving away from the table, down means moving towards the table.

Answer with the direction corresponding to how the robot should immediately move to solve the task.
If the task has multiple steps, do those steps in order, and provide the direction for the immediate next step ONLY.
"""
    if has_relevant_objects:
        prompt += "First, list all relevant objects and their pixel coordinates in the image. "
    if has_reasoning:
        prompt += """
Provide a one sentence reasoning of what the robot's immediate subtask is and where relevant objects are located, e.g.,
- The drawer on the left is not yet open and the gripper is far from it, so the robot should move to approach the handle.
- The gripper is close to the handle but the drawer on the right is not open, so the robot should pull it open by moving away from the drawer.
- The ketchup bottle is near the back left of the table and the gripper is far from it, so the robot should move backward to grasp it.
- The gripper is holding the milk, so it should move above the tray on the left.
- The chocolate pudding is inside the drawer on the right and the gripper is above it, so the robot should move to the handle to push the drawer closed.
- The middle black bowl is still on the right side of the table between the two other bowls and the gripper is above it, so it should position for a grasp.
- The salad dressing is grasped and far from basket on the right, the robot must move up to clear the basket's walls before placing.
- The bowl is on top of the cabinet on the left, so the robot needs to move significant up before it can grasp.
- The stove knob is behind the stove, so to turn it off, it needs to move back.

Hints: 
- The ketchup is in a bottle while the tomato sauce is in a can. The chocolate pudding is in a brown box. The cookies are in a yellow, white, and red box. The ramekin is grey.
- The robot can push or pull drawers and doors open or closed without fully grasping the handle. In this case, it is important to move next to the handle before manipulating.
- Opening drawers tend to require moving in the opposite direction, toward the drawer cabinet: if the drawer cabinet is on the left, the robot must pull right. To close it, the robot must move toward the main drawer cabinet.
- The language will give a hint on the most important direction:
    - If the task involves the front bowl, the most important direction is forward. If it's the back bowl, the most important direction is backward.
    - This is not always the case though! E.g., the middle bowl may be right of the robot gripper even if it's in the middle, so the most important direction is right, not forward.
- Moving up, down, or backwards is very important in certain situations:
    - Moving up is especially important for when the target object is high up on top of an object or when the robot needs to clear an obstacle (e.g., when putting something in a high drawer).
    - If the gripper is too low to grasp, it should move up first before manipulating, as it may otherwise collide with the object.
    - If the gripper is too high above the object, it may also need to move down first to grasp, especially for small objects that are easy to miss.
    - Moving backwards is especially important when objects are closer to the background, since moving forward can obstruct the view of the target object and make it harder to find and grasp. 
"""

    prompt += "The output is a json with fields:\n"
    if has_relevant_objects:
        prompt += "- 'relevant_objects' which is a list of relevant objects, along with their pixel coordinates [row, column] in the static camera view. Exclude the gripper.\n"
    if has_reasoning:
        prompt += "- 'reasoning' for the one sentence reasoning. Be sure to mention all relevant objects for the subtask and their spatial relationships.\n"
    prompt += "- 'motion' for the direction, which should be one of [forward, backward, left, right, up, down, manipulate].\n"
    prompt += "- 'secondary_motion' for a second direction if the motion is a combination of two directions, which should also be one of [forward, backward, left, right, up, down], or 'none' if the motion is not a combination of two directions.\n"

    return prompt

def andy_prompt(language, pixel_coords, image_annotations="directions", has_reasoning=True, has_relevant_objects=True):

    prompt = f"""
You are an expert giving commands to a robot gripper from a third-person view. Focus on the gripper (centered at the top of the blue line), not the base of the arm. The blue line coming down from the gripper ends at the table surface (but is NOT an object, only a guide for navigation).

The task is: {language}
The task language refers to locations from the camera's perspective. We should use the following steps to get to our solution:

1. Understand the task: left and right are from the image's perspective. Front is closer to the foreground, back is closer to the background and the robot arm's base. Up is away from the table, down is closer to it.
2a. Output one line describing the immediate next steps to accomplish this task. If we are still far from our next destination, we should say how we should move spatially to get there. If we are close, describe whether smaller (fine) motor adjustments are necessary or if spatial movement is sufficient. If manipulation may be in progress (gripper not closed around an object and not open and away from object) default towards fine motor skills.
2b. Use the bottom of the blue line (on the table surface) to judge whether the gripper needs to move closer (bring bottom of line towards bottom of image) or farther (bottom of line towards top of image) from the camera. In these situations, default to a zero z-axis command unless the gripper is roughly aligned with the object or needs to move up to avoid obstruction.
3. Output our structured action: Set the "fine" flag if fine motor skills (e.g. positioning, grasping, pushing, pulling, rotating) are needed as the next low-level action. Otherwise, give the principal axes of the next spatial motion in [x, y, z] space. If we could potentially get stuck on nearby obstacles, prefer to move in the x-y plane before moving down and prefer to move up before moving in the x-y plane.

The output should be a JSON with fields:
"reasoning": "<brief 1 sentence reasoning following the steps indicated above>"
"fine": bool, 
"coords": [x, y, z] with each of x, y, z in -1, 0, 1.

`fine`:
False = coarse motion: use `coords` to steer. Set `coords` to the discrete direction the gripper should move next; combine axes when motion is oblique.
True = fine / manipulate (close fingers on object, place, hold steady, fine vertical adjustments). When `fine = True`, `coords` should be `[0, 0, 0]`.

Axes:
x = **farther** from camera (-1) / none (0) / **closer** to camera (+1)
y = image **left** (-1) / none (0) / image **right** (+1)
z = world **down** (-1) / none (0) / world **up** (+1)
"""

    return prompt

def andy_prompt_hint_action_amount(language, pixel_coords, image_annotations="directions", has_reasoning=True, has_relevant_objects=True):

    prompt = f"""
You are an expert giving commands to a robot gripper from a third-person view. Focus on the gripper (centered at the top of the blue line), not the base of the arm. The blue line coming down from the gripper ends at the table surface (but is NOT an object, only a guide for navigation).

The task is: {language}
The task language refers to locations from the camera's perspective. We should use the following steps to get to our solution:

1. Understand the task: left and right are from the image's perspective. Front is closer to the foreground, back is closer to the background and the robot arm's base. Up is away from the table, down is closer to it.
2a. Output one line describing the immediate next steps to accomplish this task. If we are still far from our next destination, we should say how we should move spatially to get there. If we are close, describe whether smaller (fine) motor adjustments are necessary or if spatial movement is sufficient. If manipulation may be in progress (gripper not closed around an object and not open and away from object) default towards fine motor skills.
2b. Use the bottom of the blue line (on the table surface) to judge whether the gripper needs to move closer (bring bottom of line towards bottom of image) or farther (bottom of line towards top of image) from the camera. In these situations, default to a zero z-axis command unless the gripper is roughly aligned with the object or needs to move up to avoid obstruction.
3. Output our structured action: Set the "fine" flag if fine motor skills (e.g. positioning, grasping, pushing, pulling, rotating) are needed as the next low-level action. Otherwise, give the principal axes of the next spatial motion in [x, y, z] space. If we could potentially get stuck on nearby obstacles, prefer to move in the x-y plane before moving down and prefer to move up before moving in the x-y plane.
4. Use the "motion_amount" field to determine how much to move. E.g., if the gripper is far from the target object, "motion_amount" should be "more" to indicate that significant motion in the specified direction is needed. If the gripper is close to the target object, "motion_amount" should be "less" to indicate that only a small adjustment in the specified direction is needed.

Hints:
- The ketchup is in a bottle, while the tomato sauce is in a red can.
- "Middle" does not necessarily mean centered in the table, it means relative to other objects. E.g., if there are three bowls, then the middle bowl is the one that is between the other two, even if it's not in the middle of the scene.

The output should be a JSON with fields:
"reasoning": str, brief 1 sentence reasoning following the steps indicated above.
"fine": bool.
"coords": [x, y, z] with each of x, y, z in -1, 0, 1.
"motion_amount": str, either "less" or "more". 

`fine`:
False = coarse motion: use `coords` to steer. Set `coords` to the discrete direction the gripper should move next; combine axes when motion is oblique.
True = fine / manipulate (close fingers on object, place, hold steady, fine vertical adjustments). When `fine = True`, `coords` should be `[0, 0, 0]`.

Axes for coords:
x = **farther** from camera (-1) / none (0) / **closer** to camera (+1)
y = image **left** (-1) / none (0) / image **right** (+1)
z = world **down** (-1) / none (0) / world **up** (+1)

`motion_amount`:
"less" = Less motion in the specified direction is needed.
"more" = Significant motion in the specified direction is needed.
"""
    return prompt

def andy_prompt_hint_action_amount_conservative(language, pixel_coords, image_annotations="directions", has_reasoning=True, has_relevant_objects=True):

    prompt = f"""
You are an expert giving commands to a robot gripper from a third-person view. Focus on the gripper (centered at the top of the blue line), not the base of the arm. The blue line coming down from the gripper ends at the table surface (but is NOT an object, only a guide for navigation).

The task is: {language}
The task language refers to locations from the camera's perspective. We should use the following steps to get to our solution:

1. Understand the task: left and right are from the image's perspective. Front is closer to the foreground, back is closer to the background and the robot arm's base. Up is away from the table, down is closer to it.
2a. Output one line describing the immediate next steps to accomplish this task. If we are still far from our next destination, we should say how we should move spatially to get there. If we are close, describe whether smaller (fine) motor adjustments are necessary or if spatial movement is sufficient. If manipulation may be in progress (gripper not closed around an object and not open and away from object) default towards fine motor skills.
2b. Use the bottom of the blue line (on the table surface) to judge whether the gripper needs to move closer (bring bottom of line towards bottom of image) or farther (bottom of line towards top of image) from the camera. In these situations, default to a zero z-axis command unless the gripper is roughly aligned with the object or needs to move up to avoid obstruction.
3. Output our structured action: Set the "fine" flag if fine motor skills (e.g. positioning, grasping, pushing, pulling, rotating) are needed as the next low-level action. Otherwise, give the principal axes of the next spatial motion in [x, y, z] space. If we could potentially get stuck on nearby obstacles, prefer to move in the x-y plane before moving down and prefer to move up before moving in the x-y plane.
4. Use the "motion_amount" field to determine how much to move. E.g., if the gripper is far from the target object, "motion_amount" should be "more" to indicate that significant motion in the specified direction is needed. If the gripper is close to the target object, "motion_amount" should be "less" to indicate that only a small adjustment in the specified direction is needed.

Hints:
- The ketchup is in a bottle, while the tomato sauce is in a red can.
- "Middle" does not necessarily mean centered in the table, it means relative to other objects. E.g., if there are three bowls, then the middle bowl is the one that is between the other two, even if it's not in the middle of the scene.

The output should be a JSON with fields:
"reasoning": str, brief 1 sentence reasoning following the steps indicated above.
"fine": bool.
"coords": [x, y, z] with each of x, y, z in -1, 0, 1.
"motion_amount": str, either "less" or "more". 

`fine`:
False = coarse motion: use `coords` to steer. Set `coords` to the discrete direction the gripper should move next; combine axes when motion is oblique.
True = fine / manipulate (close fingers on object, place, hold steady, fine vertical adjustments). When `fine = True`, `coords` should be `[0, 0, 0]`.

Axes for coords:
x = **farther** from camera (-1) / none (0) / **closer** to camera (+1)
y = image **left** (-1) / none (0) / image **right** (+1)
z = world **down** (-1) / none (0) / world **up** (+1)

`motion_amount`:
"less" = Less motion in the specified direction is needed.
"more" = Significant motion in the specified direction is needed.

If you are close to grasping or placing an object, ALWAYS prefer outputting fine manipulation over coords and less motion! Motion should only be used for larger adjustments.
"""
    return prompt

def andy_prompt_hint_action_amount_transfer(language, pixel_coords, image_annotations="directions", has_reasoning=True, has_relevant_objects=True):

    prompt = f"""
You are an expert giving commands to a robot gripper from a third-person view. Focus on the gripper (centered at the top of the blue line), not the base of the arm. The blue line coming down from the gripper ends at the table surface (but is NOT an object, only a guide for navigation).

The task is: {language}
The task language refers to locations from the camera's perspective. We should use the following steps to get to our solution:

1. Understand the task: left and right are from the image's perspective. Front is closer to the foreground, back is closer to the background and the robot arm's base. Up is away from the table, down is closer to it.
2a. Output one line describing the immediate next steps to accomplish this task. If we are still far from our next destination, we should say how we should move spatially to get there. If we are close, describe whether smaller (fine) motor adjustments are necessary or if spatial movement is sufficient. If manipulation may be in progress (gripper not closed around an object and not open and away from object) default towards fine motor skills.
2b. Use the bottom of the blue line (on the table surface) to judge whether the gripper needs to move closer (bring bottom of line towards bottom of image) or farther (bottom of line towards top of image) from the camera. In these situations, default to a zero z-axis command unless the gripper is roughly aligned with the object or needs to move up to avoid obstruction.
3. Output our structured action: Set the "fine" flag if fine motor skills (e.g. positioning, grasping, pushing, pulling, rotating) are needed as the next low-level action. Otherwise, give the principal axes of the next spatial motion in [x, y, z] space. If we could potentially get stuck on nearby obstacles, prefer to move in the x-y plane before moving down and prefer to move up before moving in the x-y plane.
4. Use the "motion_amount" field to determine how much to move. E.g., if the gripper is far from the target object, "motion_amount" should be "more" to indicate that significant motion in the specified direction is needed. If the gripper is close to the target object, "motion_amount" should be "less" to indicate that only a small adjustment in the specified direction is needed.

Hints:
- The alphabet soup is in a blue can, while the tomato sauce is in a red can. 
- The ramekin is white, the cookie box is mainly yellow and red. 
- The salad dressing is in a white and green bottle. The ketchup is in a red bottle with a white lid. The BBQ sauce is in a small red bottle.
- The butter is in a red box, while the cream cheese is in a blue box.
- "Middle" does not necessarily mean centered in the table, it means relative to other objects. E.g., if there are three bowls, then the middle bowl is the one that is between the other two, even if it's not in the middle of the scene.

The output should be a JSON with fields:
"reasoning": str, brief 1 sentence reasoning following the steps indicated above.
"fine": bool.
"coords": [x, y, z] with each of x, y, z in -1, 0, 1.
"motion_amount": str, either "less" or "more". 

`fine`:
False = coarse motion: use `coords` to steer. Set `coords` to the discrete direction the gripper should move next; combine axes when motion is oblique.
True = fine / manipulate (close fingers on object, place, hold steady, fine vertical adjustments). When `fine = True`, `coords` should be `[0, 0, 0]`.

Axes for coords:
x = **farther** from camera (-1) / none (0) / **closer** to camera (+1)
y = image **left** (-1) / none (0) / image **right** (+1)
z = world **down** (-1) / none (0) / world **up** (+1)

`motion_amount`:
"less" = Less motion in the specified direction is needed.
"more" = Significant motion in the specified direction is needed.

If you are close to grasping or placing an object, ALWAYS prefer outputting fine manipulation over coords and less motion! Motion should only be used for larger adjustments.
"""

    return prompt

class RelevantObject(BaseModel):
    name: str = Field(description="Name of relevant object.")
    location: Tuple[int, int] = Field(description="Pixel coordinates.")

def build_vlm_output_model(
        has_reasoning: bool, 
        has_relevant_objects: bool, 
        motions: list = ["forward", "backward", "left", "right", "up", "down"],
        secondary_motions: Optional[list] = None,
        is_vector_output: bool = False,
        motion_amounts: Optional[list] = None
    ):
    fields = {}

    if is_vector_output: # Used for Andy's prompt where the output is a motion vector and a fine/coarse flag instead of a discrete direction.
        fields["reasoning"] = (
            str,
            Field(description="False for coarse motion, True for fine motor skills")
        )
        fields["fine"] = (
            bool,
            Field(description="False for coarse motion, True for fine motor skills")
        )
        fields["coords"] = (
            Tuple[Literal[-1, 0, 1], Literal[-1, 0, 1], Literal[-1, 0, 1]],
            Field(description="Motion vector in x, y, z with values in -1, 0, 1")
        )
        
    else:
        if has_relevant_objects:
            fields["relevant_objects"] = (
                List[RelevantObject],
                Field(description="Relevant objects with pixel coordinates")
            )

        if has_reasoning:
            fields["reasoning"] = (
                str,
                Field(description="One sentence reasoning")
            )

        # motion is always required
        fields["motion"] = (
            Literal[*motions],
            Field(description="Next movement direction")
        )
        if secondary_motions is not None:
            fields["secondary_motion"] = (
                Literal[*secondary_motions],
                Field(description="Second movement direction if motion is a combination of two directions, otherwise 'none'")
            )

    if motion_amounts is not None:
        fields["motion_amount"] = (
            Literal[*motion_amounts],
            Field(description="Amount of motion needed in the specified direction")
        )

    return create_model("VLMOutput", **fields)

def direction_to_vector(direction):
    if direction == "forward":
        return np.array([1, 0, 0])
    elif direction == "backward":
        return np.array([-1, 0, 0])
    elif direction == "right":
        return np.array([0, 1, 0])
    elif direction == "left":
        return np.array([0, -1, 0])
    elif direction == "up":
        return np.array([0, 0, 1])
    elif direction == "down":
        return np.array([0, 0, -1])
    elif direction == "manipulate":
        return np.array([0, 0, 0]) # No specific direction, just manipulate in place
    else:
        raise ValueError(f"Unknown direction: {direction}")
    
def vector_to_direction(action, is_planar=False):
    if action[0] != 0:
        direction = "forward" if action[0] > 0 else "backward"
    elif action[1] != 0:
        direction = "right" if action[1] > 0 else "left"
    elif action[2] != 0:
        if not is_planar:
            direction = "up" if action[2] > 0 else "down"
        else:
            direction = "manipulate"
    else:
        direction = "manipulate" if is_planar else "none"
    return direction

def project_to_pixels(point_3d, camera_transformation_matrix):
    point_3d_homogeneous = np.append(point_3d, 1)  # Convert to homogeneous coordinates
    pixel_coords_homogeneous = camera_transformation_matrix @ point_3d_homogeneous
    pixel_coords = pixel_coords_homogeneous[:2] / pixel_coords_homogeneous[2]  # Convert back to Cartesian coordinates
    return pixel_coords.astype(int)

def table_point_to_pixels(point_3d, camera_transformation_matrix, env):
    table_height = env.env.workspace_offset[-1]
    point_3d_on_table = np.array([point_3d[0], point_3d[1], table_height])
    return project_to_pixels(point_3d_on_table, camera_transformation_matrix)

def get_camera_transform_matrix(env, res=256, camera_name="agentview"):
    return camera_utils.get_camera_transform_matrix(env.sim, camera_name, res, res)

# Steering action strategy functions, which convert VLM outputs into actions.
# NOTE: All of them return unnormalized actions in the original action space of the model.

def unnormalize_action(normalized_action, model):
    # TODO: Make not hardcoded, assumes first output transform is unnormalize.
    unnormalized_action = model._output_transform.transforms[0](
        {"actions": normalized_action, 
         "state": np.zeros([8]) # dummy state
    })["actions"]
    return unnormalized_action

def use_normalized_cardinal_action(direction, secondary_direction, model, cardinal_magnitude=0.5, full_chunk_len=10):
    """
    Define the cardinal action in normalized action space, 
    then unnormalize it to get the action in the original action space of the model.
    """
    expert_vector = direction_to_vector(direction) * cardinal_magnitude
    normalized_expert_action = np.zeros([1, full_chunk_len, 32]) # [1, full_chunk_len, 32]
    normalized_expert_action[..., :3] = expert_vector.reshape(1, 1, 3) # [1, full_chunk_len, 3]
    normalized_expert_action = np.array(normalized_expert_action) # [1, full_chunk_len, 32]

    return unnormalize_action(normalized_expert_action, model)

def use_unnormalized_cardinal_action_absolute(direction, secondary_direction, model, cardinal_magnitude=0.5, full_chunk_len=10):
    """
    Define the cardinal action in unnormalized action space.
    The magnitude is the absolute value of the action in the cardinal direction.
    """
    expert_vector = direction_to_vector(direction) * cardinal_magnitude
    unnormalized_expert_action = np.zeros([1, full_chunk_len, 32]) # [1, full_chunk_len, 32]
    unnormalized_expert_action[..., :3] = expert_vector.reshape(1, 1, 3) # [1, full_chunk_len, 3]
    return unnormalized_expert_action

def use_unnormalized_cardinal_action_relative(direction, secondary_direction, model, cardinal_magnitude=0.5, full_chunk_len=10):
    """
    Define the cardinal action in unnormalized action space.
    The magnitude is relative to the current action, i.e., we add the cardinal vector to the current action.
    """
    expert_vector = direction_to_vector(direction) * cardinal_magnitude
    # TODO: Make not hardcoded, assumes first output transform is unnormalize.
    model_unnormalize_fn = model._output_transform.transforms[0]
    if model_unnormalize_fn.use_quantiles:
        cardinal_mins = model._output_transform.transforms[0].norm_stats["actions"].q01[:3]
        cardinal_maxs = model._output_transform.transforms[0].norm_stats["actions"].q99[:3]
        
        cardinal_means = (cardinal_maxs + cardinal_mins) / 2
        cardinal_bounds = (cardinal_maxs - cardinal_mins) / 2
        cardinal_expert_action = expert_vector * cardinal_bounds + cardinal_means
        unnormalized_expert_action = np.zeros([1, full_chunk_len, 32]) # [1, full_chunk_len, 32]
        unnormalized_expert_action[..., :3] = cardinal_expert_action.reshape(1, 1, 3) # [1, full_chunk_len, 3]
        return unnormalized_expert_action
    else:
        raise NotImplementedError("Relative cardinal action is only implemented for quantile normalization right now.")
    
def use_unnormalized_compass_action_relative(direction, secondary_direction, model, cardinal_magnitude=0.5, full_chunk_len=10):
    """
    Define the cardinal action in unnormalized action space.
    The magnitude is relative to the current action, i.e., we add the cardinal vector to the current action.
    """
    expert_vector = direction_to_vector(direction)
    if secondary_direction is not None and secondary_direction != "none":
        expert_vector += direction_to_vector(secondary_direction)

    if np.linalg.norm(expert_vector) > 0:
        expert_vector = expert_vector / np.linalg.norm(expert_vector) * cardinal_magnitude

    # TODO: Make not hardcoded, assumes first output transform is unnormalize.
    model_unnormalize_fn = model._output_transform.transforms[0]
    if model_unnormalize_fn.use_quantiles:
        cardinal_mins = model._output_transform.transforms[0].norm_stats["actions"].q01[:3]
        cardinal_maxs = model._output_transform.transforms[0].norm_stats["actions"].q99[:3]
        
        cardinal_means = (cardinal_maxs + cardinal_mins) / 2
        cardinal_bounds = (cardinal_maxs - cardinal_mins) / 2
        cardinal_expert_action = expert_vector * cardinal_bounds + cardinal_means
        unnormalized_expert_action = np.zeros([1, full_chunk_len, 32]) # [1, full_chunk_len, 32]
        unnormalized_expert_action[..., :3] = cardinal_expert_action.reshape(1, 1, 3) # [1, full_chunk_len, 3]
        return unnormalized_expert_action
    else:
        raise NotImplementedError("Relative cardinal action is only implemented for quantile normalization right now.")
    
def use_unnormalized_vector_action_relative(coords, model, cardinal_magnitude=0.5, full_chunk_len=10):
    """
    Define the vector action in unnormalized action space. Used with Andy's prompt.
    The magnitude is relative to the current action, i.e., we add the cardinal vector to the current action.
    """
    expert_vector = np.array(coords)

    if np.linalg.norm(expert_vector) > 0:
        expert_vector = expert_vector / np.linalg.norm(expert_vector) * cardinal_magnitude

    # TODO: Make not hardcoded, assumes first output transform is unnormalize.
    model_unnormalize_fn = model._output_transform.transforms[0]
    if model_unnormalize_fn.use_quantiles:
        cardinal_mins = model._output_transform.transforms[0].norm_stats["actions"].q01[:3]
        cardinal_maxs = model._output_transform.transforms[0].norm_stats["actions"].q99[:3]
        
        cardinal_means = (cardinal_maxs + cardinal_mins) / 2
        cardinal_bounds = (cardinal_maxs - cardinal_mins) / 2
        cardinal_expert_action = expert_vector * cardinal_bounds + cardinal_means
        unnormalized_expert_action = np.zeros([1, full_chunk_len, 32]) # [1, full_chunk_len, 32]
        unnormalized_expert_action[..., :3] = cardinal_expert_action.reshape(1, 1, 3) # [1, full_chunk_len, 3]
        return unnormalized_expert_action
    else:
        raise NotImplementedError("Relative cardinal action is only implemented for quantile normalization right now.")
    
# Adaptive steering magnitude function
def less_more_steering_magnitude(output_dict, less_amount=0.5, more_amount=1.):
    motion_amount = output_dict.get("motion_amount", "less")
    if motion_amount == "less":
        return less_amount
    elif motion_amount == "more":
        return more_amount
    else:
        raise ValueError(f"Unknown motion amount: {motion_amount}")
    
def make_down_into_manipulate(output_dict):
    fine = output_dict["fine"]
    coords = np.array(output_dict["coords"])
    if coords[2] < 0: # If the motion is down, change it to manipulate and set the motion vector to zero.
        fine, coords = True, np.array([0, 0, 0])
    return fine, coords
    