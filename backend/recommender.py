"""
DiaWise-AI Personalized Health Recommendation Engine
======================================================
Generates tailored diet, exercise, calorie, and water intake
recommendations based on patient features and prediction score.

Uses clinical guidelines and evidence-based thresholds to produce
actionable, personalized health advice.
"""


def classify_bmi(bmi):
    """Classifies BMI into clinical categories."""
    if bmi < 18.5:
        return "underweight"
    elif bmi < 25.0:
        return "normal"
    elif bmi < 30.0:
        return "overweight"
    else:
        return "obese"


def classify_glucose(glucose):
    """Classifies glucose level into risk categories."""
    if glucose < 100:
        return "normal"
    elif glucose < 140:
        return "pre_diabetic"
    else:
        return "diabetic"


def classify_bp(bp):
    """Classifies blood pressure into categories."""
    if bp < 80:
        return "normal"
    elif bp < 90:
        return "elevated"
    else:
        return "high"


def classify_age_group(age):
    """Classifies age into activity-appropriate groups."""
    if age < 30:
        return "young"
    elif age < 50:
        return "middle"
    else:
        return "senior"


def get_risk_level(probability):
    """Maps prediction probability to risk level."""
    if probability < 0.3:
        return "Low"
    elif probability < 0.5:
        return "Moderate"
    elif probability < 0.7:
        return "High"
    else:
        return "Very High"


# ============================================
# Diet Recommendations
# ============================================
def get_diet_recommendations(glucose, bmi, blood_pressure, age, risk_prob):
    """
    Generates personalized diet recommendations based on
    glucose level, BMI, blood pressure, age, and risk score.

    Returns a dict with meal plan, foods to eat, foods to avoid,
    and specific dietary advice.
    """
    glucose_cat = classify_glucose(glucose)
    bmi_cat = classify_bmi(bmi)
    risk_level = get_risk_level(risk_prob)

    recommendations = {
        "risk_level": risk_level,
        "diet_focus": "",
        "meals": {},
        "foods_to_eat": [],
        "foods_to_avoid": [],
        "special_advice": [],
    }

    # --- Diet Focus ---
    if glucose_cat == "diabetic":
        recommendations["diet_focus"] = (
            "Strict glycemic control diet — focus on low-GI foods, "
            "complex carbohydrates, and portion control."
        )
    elif glucose_cat == "pre_diabetic":
        recommendations["diet_focus"] = (
            "Pre-diabetes management diet — moderate carb intake, "
            "increase fiber, and avoid refined sugars."
        )
    else:
        recommendations["diet_focus"] = (
            "Balanced nutrition for diabetes prevention — maintain "
            "healthy eating patterns with whole foods."
        )

    # --- Meal Plans (base) ---
    recommendations["meals"] = {
        "breakfast": [],
        "mid_morning_snack": [],
        "lunch": [],
        "evening_snack": [],
        "dinner": [],
    }

    # Breakfast options based on glucose & BMI
    if glucose_cat in ("diabetic", "pre_diabetic"):
        recommendations["meals"]["breakfast"] = [
            "🥣 Steel-cut oatmeal with cinnamon and walnuts",
            "🥚 Vegetable egg-white omelette with whole grain toast",
            "🫐 Greek yogurt parfait with berries and flaxseeds",
            "🥑 Avocado toast on whole grain bread with a boiled egg",
        ]
    else:
        recommendations["meals"]["breakfast"] = [
            "🥣 Whole grain cereal with low-fat milk and banana",
            "🥞 Multigrain pancakes with fresh fruits",
            "🥚 Scrambled eggs with whole wheat toast and avocado",
            "🫐 Smoothie bowl with mixed berries and granola",
        ]

    # Snacks
    recommendations["meals"]["mid_morning_snack"] = [
        "🥜 A handful of almonds or walnuts (15-20 nuts)",
        "🍎 Apple slices with 1 tbsp peanut butter",
        "🥕 Carrot and cucumber sticks with hummus",
        "🫘 Roasted chickpeas (¼ cup)",
    ]

    # Lunch
    if bmi_cat in ("overweight", "obese"):
        recommendations["meals"]["lunch"] = [
            "🥗 Grilled chicken salad with olive oil dressing",
            "🐟 Baked salmon with quinoa and steamed broccoli",
            "🥙 Whole wheat wrap with turkey, lettuce, and veggies",
            "🍲 Lentil soup with a side of mixed greens",
        ]
    else:
        recommendations["meals"]["lunch"] = [
            "🍗 Grilled chicken breast with brown rice and vegetables",
            "🐟 Pan-seared fish with sweet potato and asparagus",
            "🥗 Mediterranean grain bowl with chickpeas and feta",
            "🍲 Vegetable stir-fry with tofu and brown rice",
        ]

    # Evening snack
    recommendations["meals"]["evening_snack"] = [
        "🍵 Green tea with 2-3 whole grain crackers",
        "🥜 Mixed nuts and seeds trail mix (small portion)",
        "🍊 One medium orange or a small pear",
        "🥛 A glass of buttermilk or low-fat yogurt",
    ]

    # Dinner
    if glucose_cat == "diabetic":
        recommendations["meals"]["dinner"] = [
            "🥗 Grilled fish with large portion of leafy greens",
            "🍲 Vegetable and lean chicken stew (no added starch)",
            "🥒 Zucchini noodles with marinara and grilled shrimp",
            "🫘 Black bean and vegetable bowl with salsa (no rice)",
        ]
    else:
        recommendations["meals"]["dinner"] = [
            "🍗 Herb-roasted chicken with roasted vegetables",
            "🐟 Grilled salmon with steamed asparagus and quinoa",
            "🍲 Turkey and vegetable chili with whole grain bread",
            "🥘 Lean beef stir-fry with brown rice and bok choy",
        ]

    # --- Foods to Eat ---
    recommendations["foods_to_eat"] = [
        "🥦 Non-starchy vegetables (broccoli, spinach, kale, peppers)",
        "🫘 Legumes (lentils, chickpeas, black beans)",
        "🐟 Fatty fish (salmon, sardines, mackerel — rich in omega-3)",
        "🥜 Nuts and seeds (almonds, walnuts, chia seeds, flaxseeds)",
        "🍇 Low-GI fruits (berries, apples, pears, citrus)",
        "🌾 Whole grains (oats, quinoa, brown rice, barley)",
        "🥑 Healthy fats (avocado, olive oil, coconut oil in moderation)",
        "🧄 Cinnamon, turmeric, and fenugreek (shown to help blood sugar)",
    ]

    # --- Foods to Avoid ---
    recommendations["foods_to_avoid"] = [
        "🍬 Refined sugars (candy, pastries, sugary cereals)",
        "🥤 Sugary beverages (soda, fruit juice, sweetened coffee)",
        "🍞 White bread, white rice, and refined flour products",
        "🍟 Deep-fried foods and trans fats",
        "🥓 Processed meats (bacon, sausages, hot dogs)",
        "🍺 Excessive alcohol consumption",
    ]

    if glucose_cat == "diabetic":
        recommendations["foods_to_avoid"].extend([
            "🍌 High-GI fruits in excess (watermelon, pineapple, ripe banana)",
            "🥔 Starchy vegetables in large portions (potatoes, corn)",
        ])

    # --- Special Advice ---
    if bmi_cat == "obese":
        recommendations["special_advice"].append(
            "📉 Aim for a caloric deficit of 500 kcal/day to lose ~0.5 kg/week safely."
        )
    if bmi_cat == "overweight":
        recommendations["special_advice"].append(
            "⚖️ Focus on portion control and reducing processed food intake."
        )
    if glucose_cat == "diabetic":
        recommendations["special_advice"].append(
            "🩸 Monitor blood glucose regularly and consult your doctor about "
            "carb counting."
        )
    if glucose_cat == "pre_diabetic":
        recommendations["special_advice"].append(
            "⏰ Eat meals at regular intervals to maintain stable blood sugar."
        )
    if classify_bp(blood_pressure) == "high":
        recommendations["special_advice"].append(
            "🧂 Reduce sodium intake to less than 2,300 mg/day. "
            "Follow the DASH diet principles."
        )
    if age >= 50:
        recommendations["special_advice"].append(
            "🦴 Include calcium and vitamin D rich foods for bone health."
        )
    if risk_level in ("High", "Very High"):
        recommendations["special_advice"].append(
            "🏥 Schedule regular health check-ups every 3-6 months "
            "with your healthcare provider."
        )

    return recommendations


# ============================================
# Exercise Recommendations
# ============================================
def get_exercise_recommendations(age, bmi, glucose, blood_pressure, risk_prob):
    """
    Generates personalized exercise plan based on patient profile.

    Returns weekly schedule with activity types, duration,
    intensity, and estimated calorie burn.
    """
    age_group = classify_age_group(age)
    bmi_cat = classify_bmi(bmi)
    risk_level = get_risk_level(risk_prob)

    recommendations = {
        "exercise_goal": "",
        "weekly_target": "",
        "activities": [],
        "weekly_schedule": {},
        "precautions": [],
        "estimated_weekly_burn": 0,
    }

    # --- Exercise Goal ---
    if bmi_cat in ("overweight", "obese"):
        recommendations["exercise_goal"] = (
            "Weight management and metabolic improvement through "
            "combined cardio and strength training."
        )
    elif risk_level in ("High", "Very High"):
        recommendations["exercise_goal"] = (
            "Blood sugar regulation and insulin sensitivity improvement "
            "through regular physical activity."
        )
    else:
        recommendations["exercise_goal"] = (
            "Maintaining fitness and preventing diabetes through "
            "an active lifestyle."
        )

    # --- Weekly Target ---
    if age_group == "senior":
        recommendations["weekly_target"] = "150 minutes of moderate activity per week"
        base_intensity = "moderate"
    elif bmi_cat == "obese":
        recommendations["weekly_target"] = "200-250 minutes of moderate-to-vigorous activity per week"
        base_intensity = "moderate"
    else:
        recommendations["weekly_target"] = "150-300 minutes of moderate-to-vigorous activity per week"
        base_intensity = "moderate-vigorous"

    # --- Activity Recommendations ---
    if age_group == "young":
        recommendations["activities"] = [
            {"name": "🏃 Jogging/Running", "duration": "30-45 min", "intensity": "Vigorous",
             "calories_per_session": 350, "frequency": "3x/week"},
            {"name": "🏋️ Strength Training", "duration": "30-40 min", "intensity": "Moderate-High",
             "calories_per_session": 250, "frequency": "3x/week"},
            {"name": "🚴 Cycling", "duration": "30-45 min", "intensity": "Moderate-Vigorous",
             "calories_per_session": 300, "frequency": "2x/week"},
            {"name": "🧘 Yoga/Stretching", "duration": "20-30 min", "intensity": "Low",
             "calories_per_session": 100, "frequency": "2x/week"},
            {"name": "🏊 Swimming", "duration": "30 min", "intensity": "Moderate",
             "calories_per_session": 280, "frequency": "1x/week"},
        ]
    elif age_group == "middle":
        recommendations["activities"] = [
            {"name": "🚶 Brisk Walking", "duration": "30-45 min", "intensity": "Moderate",
             "calories_per_session": 200, "frequency": "5x/week"},
            {"name": "🏋️ Resistance Training", "duration": "25-35 min", "intensity": "Moderate",
             "calories_per_session": 200, "frequency": "3x/week"},
            {"name": "🚴 Stationary Cycling", "duration": "25-30 min", "intensity": "Moderate",
             "calories_per_session": 220, "frequency": "2x/week"},
            {"name": "🧘 Yoga/Pilates", "duration": "30 min", "intensity": "Low-Moderate",
             "calories_per_session": 120, "frequency": "2x/week"},
            {"name": "🏊 Swimming/Aqua Aerobics", "duration": "30 min", "intensity": "Moderate",
             "calories_per_session": 250, "frequency": "1x/week"},
        ]
    else:  # senior
        recommendations["activities"] = [
            {"name": "🚶 Walking", "duration": "25-35 min", "intensity": "Low-Moderate",
             "calories_per_session": 150, "frequency": "5x/week"},
            {"name": "🏋️ Light Resistance Training", "duration": "20-25 min", "intensity": "Low-Moderate",
             "calories_per_session": 130, "frequency": "2x/week"},
            {"name": "🧘 Chair Yoga/Stretching", "duration": "20 min", "intensity": "Low",
             "calories_per_session": 80, "frequency": "3x/week"},
            {"name": "🏊 Water Aerobics", "duration": "25 min", "intensity": "Low-Moderate",
             "calories_per_session": 160, "frequency": "2x/week"},
            {"name": "🌿 Tai Chi", "duration": "20-30 min", "intensity": "Low",
             "calories_per_session": 100, "frequency": "2x/week"},
        ]

    # --- Weekly Schedule ---
    if age_group == "young":
        recommendations["weekly_schedule"] = {
            "Monday": "🏃 Jogging (35 min) + 🧘 Stretching (15 min)",
            "Tuesday": "🏋️ Strength Training — Upper Body (35 min)",
            "Wednesday": "🚴 Cycling (40 min)",
            "Thursday": "🏋️ Strength Training — Lower Body (35 min)",
            "Friday": "🏃 Jogging/Interval Running (30 min)",
            "Saturday": "🏊 Swimming (30 min) + 🏋️ Core Training (20 min)",
            "Sunday": "🧘 Yoga/Active Recovery (30 min) or Rest",
        }
        recommendations["estimated_weekly_burn"] = 2100
    elif age_group == "middle":
        recommendations["weekly_schedule"] = {
            "Monday": "🚶 Brisk Walking (40 min)",
            "Tuesday": "🏋️ Resistance Training — Full Body (30 min)",
            "Wednesday": "🚶 Brisk Walking (35 min) + 🧘 Stretching (15 min)",
            "Thursday": "🚴 Stationary Cycling (30 min)",
            "Friday": "🏋️ Resistance Training (30 min)",
            "Saturday": "🏊 Swimming or Aqua Aerobics (30 min)",
            "Sunday": "🧘 Yoga/Pilates (30 min) or Rest",
        }
        recommendations["estimated_weekly_burn"] = 1500
    else:  # senior
        recommendations["weekly_schedule"] = {
            "Monday": "🚶 Walking (30 min)",
            "Tuesday": "🏋️ Light Resistance Training (20 min) + 🧘 Stretching (10 min)",
            "Wednesday": "🚶 Walking (25 min) + 🧘 Chair Yoga (15 min)",
            "Thursday": "🏊 Water Aerobics (25 min)",
            "Friday": "🚶 Walking (30 min)",
            "Saturday": "🌿 Tai Chi (25 min) + 🧘 Stretching (10 min)",
            "Sunday": "🧘 Gentle Stretching (15 min) or Rest",
        }
        recommendations["estimated_weekly_burn"] = 950

    # Adjust for BMI
    if bmi_cat == "obese":
        recommendations["precautions"].append(
            "⚠️ Start with low-impact exercises (walking, swimming) and "
            "gradually increase intensity over 4-6 weeks."
        )
        recommendations["precautions"].append(
            "🦵 Avoid high-impact activities that stress joints until "
            "weight reduces."
        )
    if classify_bp(blood_pressure) == "high":
        recommendations["precautions"].append(
            "❤️ Avoid heavy weightlifting and isometric exercises. "
            "Focus on aerobic activities."
        )
        recommendations["precautions"].append(
            "📊 Monitor blood pressure before and after exercise."
        )
    if age >= 60:
        recommendations["precautions"].append(
            "🦴 Include balance exercises to prevent falls. Use support "
            "equipment if needed."
        )
    if risk_level in ("High", "Very High"):
        recommendations["precautions"].append(
            "🩺 Consult your doctor before starting any new exercise program."
        )

    return recommendations


# ============================================
# Calorie Intake Calculator
# ============================================
def calculate_calorie_intake(age, bmi, weight_kg=None, height_cm=None, gender="female",
                             activity_level="moderate"):
    """
    Calculates recommended daily calorie intake using Harris-Benedict BMR.

    Since the Pima Indians dataset doesn't include weight/height directly,
    we estimate from BMI (assuming average height for the population).

    Args:
        age: Patient age in years
        bmi: Body Mass Index
        weight_kg: Actual weight if known (optional)
        height_cm: Actual height if known (optional)
        gender: "male" or "female"
        activity_level: "sedentary", "light", "moderate", "active", "very_active"

    Returns:
        Dict with BMR, TDEE, recommended intake, and macro breakdown.
    """
    # Activity multipliers (Harris-Benedict)
    activity_multipliers = {
        "sedentary": 1.2,
        "light": 1.375,
        "moderate": 1.55,
        "active": 1.725,
        "very_active": 1.9,
    }

    # Estimate weight from BMI if not provided
    # Using average height (175 cm for men, 157 cm for women)
    if height_cm is None:
        if gender.lower() == "male":
            height_cm = 175.0
        else:
            height_cm = 157.0
    if weight_kg is None:
        height_m = height_cm / 100
        weight_kg = bmi * (height_m ** 2)

    # Harris-Benedict BMR formula
    if gender.lower() == "male":
        bmr = 88.362 + (13.397 * weight_kg) + (4.799 * height_cm) - (5.677 * age)
    else:
        bmr = 447.593 + (9.247 * weight_kg) + (3.098 * height_cm) - (4.330 * age)

    # Total Daily Energy Expenditure
    multiplier = activity_multipliers.get(activity_level, 1.55)
    tdee = bmr * multiplier

    # Adjust for weight goals based on BMI
    bmi_cat = classify_bmi(bmi)
    if bmi_cat == "obese":
        recommended = tdee - 500  # Caloric deficit for weight loss
        goal = "Weight loss (500 kcal deficit)"
    elif bmi_cat == "overweight":
        recommended = tdee - 300  # Moderate deficit
        goal = "Gradual weight loss (300 kcal deficit)"
    elif bmi_cat == "underweight":
        recommended = tdee + 300  # Surplus for weight gain
        goal = "Healthy weight gain (300 kcal surplus)"
    else:
        recommended = tdee  # Maintenance
        goal = "Weight maintenance"

    recommended = max(recommended, 1200)  # Safety floor

    # Macro breakdown (diabetes-friendly ratios)
    # 40-45% carbs, 25-30% protein, 25-30% fat
    carb_cal = recommended * 0.42
    protein_cal = recommended * 0.28
    fat_cal = recommended * 0.30

    return {
        "bmr": round(bmr),
        "tdee": round(tdee),
        "recommended_intake": round(recommended),
        "goal": goal,
        "macros": {
            "carbohydrates": {
                "calories": round(carb_cal),
                "grams": round(carb_cal / 4),
                "percentage": 42,
            },
            "protein": {
                "calories": round(protein_cal),
                "grams": round(protein_cal / 4),
                "percentage": 28,
            },
            "fat": {
                "calories": round(fat_cal),
                "grams": round(fat_cal / 9),
                "percentage": 30,
            },
        },
    }


# ============================================
# Water Intake Calculator
# ============================================
def calculate_water_intake(age, bmi, activity_level="moderate"):
    """
    Calculates recommended daily water intake.

    Based on body weight estimation from BMI and adjusted for
    age and activity level.

    Returns:
        Dict with water intake in liters and glasses.
    """
    # Estimate weight from BMI (average height 157 cm)
    height_m = 1.57
    weight_kg = bmi * (height_m ** 2)

    # Base: 30-35 mL per kg body weight
    base_ml = weight_kg * 33

    # Activity adjustment
    activity_adjustments = {
        "sedentary": 0.9,
        "light": 1.0,
        "moderate": 1.1,
        "active": 1.2,
        "very_active": 1.35,
    }
    multiplier = activity_adjustments.get(activity_level, 1.1)
    adjusted_ml = base_ml * multiplier

    # Age adjustment (seniors need slightly more hydration reminders)
    if age > 60:
        adjusted_ml *= 1.05

    liters = adjusted_ml / 1000
    glasses = adjusted_ml / 250  # Standard glass = 250 mL

    return {
        "liters": round(liters, 1),
        "glasses": round(glasses),
        "ml": round(adjusted_ml),
        "tips": [
            "💧 Drink a glass of water first thing in the morning.",
            "🕐 Sip water throughout the day rather than large amounts at once.",
            "🍋 Add lemon, cucumber, or mint for flavor without sugar.",
            "🚰 Carry a reusable water bottle as a visual reminder.",
            "☕ Limit caffeine — it can be mildly dehydrating.",
        ],
    }


# ============================================
# Combined Recommendation Generator
# ============================================
def generate_full_recommendations(patient_data, risk_probability):
    """
    Generates complete personalized health recommendations.

    Args:
        patient_data: Dict with patient features (Glucose, BMI, BloodPressure, Age, etc.)
        risk_probability: Float, predicted probability of diabetes (0-1)

    Returns:
        Dict with diet, exercise, calorie, and water recommendations.
    """
    glucose = patient_data.get("Glucose", 120)
    bmi = patient_data.get("BMI", 26)
    bp = patient_data.get("BloodPressure", 72)
    age = patient_data.get("Age", 33)
    gender = patient_data.get("Gender", "Female")

    return {
        "diet": get_diet_recommendations(glucose, bmi, bp, age, risk_probability),
        "exercise": get_exercise_recommendations(age, bmi, glucose, bp, risk_probability),
        "calories": calculate_calorie_intake(age, bmi, gender=gender),
        "water": calculate_water_intake(age, bmi),
    }
