from flask import Flask, request, jsonify, render_template, session, redirect, url_for, flash
from flask_babel import Babel, gettext as _
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
import random
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Change this for production

# -----------------------
# Simple User Storage (In production, use a database)
# -----------------------
users = {
    'admin': {
        'password': generate_password_hash('admin123'),
        'email': 'admin@example.com',
        'name': 'Administrator'
    }
}

def add_user(username, password, email, name):
    if username in users:
        return False
    users[username] = {
        'password': generate_password_hash(password),
        'email': email,
        'name': name
    }
    return True

def verify_user(username, password):
    user = users.get(username)
    if user and check_password_hash(user['password'], password):
        return user
    return None

# -----------------------
# Authentication Routes
# -----------------------
@app.route("/")
def root():
    """Redirect root to signup page"""
    return redirect(url_for('signup'))

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = verify_user(username, password)
        if user:
            session['user_id'] = username
            session['user_name'] = user['name']
            session['user_email'] = user['email']
            flash(_('Login successful!'), 'success')
            return redirect(url_for('home'))
        else:
            flash(_('Invalid username or password'), 'error')
    
    return render_template("login.html")

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form.get('username')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        email = request.form.get('email')
        name = request.form.get('name')
        
        # Validation
        if not all([username, password, confirm_password, email, name]):
            flash(_('All fields are required'), 'error')
        elif password != confirm_password:
            flash(_('Passwords do not match'), 'error')
        elif len(password) < 6:
            flash(_('Password must be at least 6 characters long'), 'error')
        else:
            if add_user(username, password, email, name):
                session['user_id'] = username
                session['user_name'] = name
                session['user_email'] = email
                flash(_('Account created successfully!'), 'success')
                return redirect(url_for('login'))  # Redirect to login after signup
            else:
                flash(_('Username already exists'), 'error')
    
    return render_template("signup.html")

@app.route("/logout")
def logout():
    session.clear()
    flash(_('You have been logged out'), 'info')
    return redirect(url_for('signup'))

# -----------------------
# Authentication Required Decorator
# -----------------------
def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash(_('Please log in to access this page'), 'warning')
            return redirect(url_for('login', next=request.url))
        return f(*args, **kwargs)
    return decorated_function

# -----------------------
# Multilingual Setup
# -----------------------
app.config['BABEL_DEFAULT_LOCALE'] = 'en'
app.config['LANGUAGES'] = {
    'en': 'English',
    'es': 'Español', 
    'fr': 'Français',
    'de': 'Deutsch',
    'hi': 'हिन्दी'
}

def get_locale():
    if 'language' in session:
        return session['language']
    return request.accept_languages.best_match(app.config['LANGUAGES'].keys())

babel = Babel(app, locale_selector=get_locale)

@app.context_processor
def inject_conf_var():
    return {
        'AVAILABLE_LANGUAGES': app.config['LANGUAGES'],
        'CURRENT_LANGUAGE': session.get('language', 'en'),
        'current_user': {
            'is_authenticated': 'user_id' in session,
            'username': session.get('user_id'),
            'name': session.get('user_name'),
            'email': session.get('user_email')
        } if 'user_id' in session else None
    }

@app.route('/language/<language>')
def set_language(language=None):
    if language in app.config['LANGUAGES']:
        session['language'] = language
    return redirect(request.referrer or url_for('home'))

# -----------------------
# ML Model Setup (same as before)
# -----------------------
SEASONS, SOILS, IRRIGS = ['summer','winter','rainy','spring','autumn','monsoon','all'], ['red','black','sandy','clay'], ['drip','canal','rainfed']
TRAIN_SAMPLES = [
    (('summer','red',50,6.5,'drip'),'Mango'), (('summer','sandy',35,6.6,'canal'),'Watermelon'), (('summer','sandy',30,6.5,'drip'),'Tomato'),
    (('summer','red',32,6.8,'drip'),'Chili'), (('summer','black',33,6.7,'drip'),'Cotton'),
    (('winter','red',22,6.2,'canal'),'Lychee'), (('winter','red',18,6.5,'canal'),'Plums'), (('winter','clay',15,6.7,'canal'),'Cabbage'),
    (('winter','sandy',12,6.5,'drip'),'Carrot'), (('winter','black',14,6.4,'canal'),'Wheat'),
    (('rainy','black',26,6.6,'rainfed'),'Jamun'), (('rainy','black',28,6.3,'rainfed'),'Rice'), (('monsoon','clay',28,6.8,'canal'),'Banana'),
    (('monsoon','red',27,6.5,'drip'),'Sugarcane'), (('rainy','sandy',25,6.4,'rainfed'),'Maize'),
    (('spring','red',30,6.5,'drip'),'Papaya'), (('spring','red',24,6.6,'drip'),'Sunflower'), (('spring','sandy',22,6.7,'drip'),'Cucumber'),
    (('spring','black',26,6.8,'canal'),'Mustard'), (('spring','clay',23,6.6,'drip'),'Peas'),
    (('autumn','red',28,6.5,'drip'),'Orange'), (('autumn','black',20,6.6,'canal'),'Barley'), (('autumn','sandy',24,6.5,'drip'),'Onion'),
    (('autumn','clay',22,6.7,'canal'),'Potato'), (('autumn','red',26,6.6,'drip'),'Grapes'),
]
X_cat, X_num, y = [], [], []
for (season,soil,temp,ph,irrig), label in TRAIN_SAMPLES:
    X_cat.append([season, soil, irrig])
    X_num.append([temp, ph])
    y.append(label)

X_cat, X_num = np.array(X_cat), np.array(X_num)
cat_transformer = OneHotEncoder(categories=[SEASONS, SOILS, IRRIGS], sparse_output=False, handle_unknown='ignore')
cat_transformer.fit(X_cat)
cat_encoded = cat_transformer.transform(X_cat)
num_scaled = np.vstack([(X_num[:,0]-10)/30, (X_num[:,1]-4)/4]).T
X_train = np.hstack([cat_encoded, num_scaled])
clf = RandomForestClassifier(n_estimators=120, random_state=42)
clf.fit(X_train, y)

def encode_single(season, soil, temp, ph, irrig):
    cat_e = cat_transformer.transform(np.array([[season, soil, irrig]]))
    num_s = np.array([[(float(temp)-10)/30, (float(ph)-4)/4]])
    return np.hstack([cat_e, num_s])

def details_for_label(label, land, unit):
    base = {
        "Mango": _("About: A tropical fruit, known as the 'King of Fruits'.\nWater: Requires moderate irrigation, especially during flowering.\nNutrients: Rich in Vitamin C, Vitamin A, and fiber.\nSoil: Well-drained loamy soil is best."),
        "Watermelon": _("About: A summer fruit with high water content (92%).\nWater: Needs frequent irrigation, every 7–10 days.\nNutrients: Rich in Vitamin C, potassium, and antioxidants.\nSoil: Sandy loam with good drainage preferred."),
        "Tomato": _("About: A widely grown vegetable used globally in cooking.\nWater: Requires regular irrigation, every 3–4 days.\nNutrients: Good source of Vitamin C, potassium, and lycopene.\nSoil: Prefers sandy loam with good fertility."),
        "Chili": _("About: Spice crop, important for culinary and medicinal use.\nWater: Needs light irrigation every 10–12 days.\nNutrients: Rich in Vitamin A, Vitamin C, and capsaicin.\nSoil: Suitable for red soil and sandy loam."),
        "Cotton": _("About: Major fiber crop used for textile production and also for oil and meal.\nWater: Requires 700–1300 mm of water during its growing season, depending on climate.\nNutrients: Rich in carbohydrates and contains some protein; cottonseed provides oil and protein.\nSoil: Thrives in well-drained loamy soil with good fertility; tolerates slightly alkaline conditions."),
        "Lychee": _("About: Tropical/subtropical fruit with sweet, juicy flavor.\nWater: Requires frequent irrigation, especially in dry season.\nNutrients: Rich in Vitamin C, B6, copper, and antioxidants.\nSoil: Grows well in deep loamy, well-drained soils."),
        "Plums": _("About: Deciduous fruit tree, thrives in cool climates.\nWater: Moderate irrigation, more during fruit development.\nNutrients: Good source of Vitamin C, Vitamin K, and fiber.\nSoil: Prefers sandy loam with good organic content."),
        "Cabbage": _("About: Leafy winter vegetable, widely consumed.\nWater: Requires regular irrigation, every 7–10 days.\nNutrients: Rich in Vitamin C, Vitamin K, and folate.\nSoil: Grows well in clay or loamy soil with good fertility."),
        "Carrot": _("About: Root vegetable, consumed raw or cooked.\nWater: Needs moderate irrigation, every 5–6 days.\nNutrients: High in Vitamin A (beta-carotene), Vitamin K, fiber.\nSoil: Prefers sandy, loose soil for root growth."),
        "Wheat": _("About: Major cereal crop and staple food grain.\nWater: Requires 450–650 mm of water during its life cycle.\nNutrients: Good source of carbohydrates, protein, Vitamin B, and iron.\nSoil: Thrives in black soil and clay loam with good fertility."),
        "Jamun": _("About: Tropical fruit, known for medicinal properties.\nWater: Moderate irrigation, more during flowering.\nNutrients: Rich in Vitamin C, iron, and antioxidants.\nSoil: Tolerant to clay and loamy soils."),
        "Rice": _("About: Staple food crop grown in water-rich areas.\nWater: Requires abundant water (1000–2000 mm); thrives in standing water.\nNutrients: Provides carbohydrates, Vitamin B1, and small amounts of protein.\nSoil: Grows best in clay or loamy soils with good water retention."),
        "Banana": _("About: Tropical fruit crop, grown year-round.\nWater: Requires 1200–2200 mm of water annually with regular irrigation.\nNutrients: Rich in potassium, Vitamin B6, Vitamin C, and fiber.\nSoil: Deep, rich loamy soil with good drainage."),
        "Sugarcane": _("About: Tall perennial grass grown for sugar production.\nWater: High water requirement, 1500–2500 mm annually.\nNutrients: Provides sucrose (energy source), small amounts of calcium and iron.\nSoil: Fertile alluvial or loamy soil preferred."),
        "Maize": _("About: Major cereal crop, grown in all seasons.\nWater: Needs 500–800 mm of water; moderate irrigation.\nNutrients: Provides carbohydrates, Vitamin B-complex, and fiber.\nSoil: Sandy loam with good drainage preferred."),
        "Papaya": _("About: Fast-growing tropical fruit crop.\nWater: Requires irrigation every 10–15 days.\nNutrients: Rich in Vitamin A, Vitamin C, and folate.\nSoil: Loamy soil with good organic matter preferred."),
        "Sunflower": _("About: Oilseed crop, also grown as ornamental.\nWater: Requires 500–700 mm during growth.\nNutrients: Rich in Vitamin E, healthy fats, and selenium.\nSoil: Best in loamy red soil with good drainage."),
        "Cucumber": _("About: Quick-growing vegetable, eaten fresh or pickled.\nWater: Requires frequent irrigation due to shallow roots.\nNutrients: High water content (95%), Vitamin K, and potassium.\nSoil: Sandy loam rich in organic matter."),
        "Mustard": _("About: Oilseed crop, also used as leafy vegetable.\nWater: Requires 350–450 mm; irrigation at flowering crucial.\nNutrients: Rich in omega-3, Vitamin K, and calcium.\nSoil: Black soil or loamy with good fertility."),
        "Peas": _("About: Cool-season legume, eaten fresh or dried.\nWater: Requires moderate irrigation every 10–12 days.\nNutrients: Rich in protein, Vitamin K, Vitamin C, and fiber.\nSoil: Well-drained loamy soil is best."),
        "Orange": _("About: Citrus fruit, widely consumed worldwide.\nWater: Moderate irrigation, 500–600 mm annually.\nNutrients: High in Vitamin C, flavonoids, and potassium.\nSoil: Well-drained sandy loam preferred."),
        "Barley": _("About: Cereal crop, used for food and brewing.\nWater: Requires 350–500 mm of water.\nNutrients: Provides carbohydrates, B-vitamins, and selenium.\nSoil: Grows best in sandy or loamy soils."),
        "Onion": _("About: Popular vegetable crop, grown in most regions.\nWater: Requires irrigation every 8–12 days.\nNutrients: Rich in Vitamin C, antioxidants, and sulfur compounds.\nSoil: Sandy loam with high organic matter."),
        "Potato": _("About: Tuber crop, important staple worldwide.\nWater: Requires 500–700 mm of water.\nNutrients: Good source of Vitamin C, potassium, and carbs.\nSoil: Loamy or sandy soil with good drainage."),
        "Grapes": _("About: Fruit crop, used for fresh eating and wine.\nWater: Irrigation every 10–15 days during dry periods.\nNutrients: Rich in Vitamin K, Vitamin C, and antioxidants.\nSoil: Red loamy soil with good drainage preferred.")
    }
    return f"{base.get(label,'')} {_('Suitable for approx')} {land} {unit}."

def image_for_label(label):
    images = {
        "Mango": "https://upload.wikimedia.org/wikipedia/commons/9/90/Hapus_Mango.jpg",
        "Watermelon": "https://upload.wikimedia.org/wikipedia/commons/4/40/Watermelons.jpg",
        "Tomato": "https://upload.wikimedia.org/wikipedia/commons/8/89/Tomato_je.jpg",
        "Chili": "https://upload.wikimedia.org/wikipedia/commons/thumb/7/74/Chili_peppers_in_Vietnam.jpg/640px-Chili_peppers_in_Vietnam.jpg",
        "Cotton": "https://static.vecteezy.com/system/resources/thumbnails/046/349/194/small/calming-ready-to-harvest-cotton-landscapes-for-web-use-free-photo.jpeg",
        "Lychee": "https://upload.wikimedia.org/wikipedia/commons/5/5c/Lychee_fruits_and_seed.jpg",
        "Plums": "https://upload.wikimedia.org/wikipedia/commons/6/6c/Plums.jpg",
        "Cabbage": "https://media.istockphoto.com/id/628246324/photo/cabbage-field-on-a-bright-sunny-day.jpg?s=612x612&w=0&k=20&c=maFFZxmwNXL4dwFx0GxGR0fUWx2jBlaXSRYH1p64AfU=",
        "Carrot": "https://images.unsplash.com/photo-1633380110125-f6e685676160?fm=jpg&q=60&w=3000&ixlib=rb-4.1.0&ixid=M3wxMjA3fDB8MHxzZWFyY2h8MTJ8fGNhcnJvdHxlbnwwfHwwfHx8MA%3D%3D",
        "Wheat": "https://5.imimg.com/data5/MF/UA/QD/SELLER-77100760/wheat-seed-hd-2967-.jpg",
        "Jamun": "https://upload.wikimedia.org/wikipedia/commons/c/c8/Syzygium_cumini_-_fruits.jpg",
        "Rice": "https://t4.ftcdn.net/jpg/04/73/73/37/360_F_473733756_rS9ps9Ko6RcIj2j7G5FVLei4NdL9717r.jpg",
        "Banana": "https://upload.wikimedia.org/wikipedia/commons/4/4f/Banana_tree.jpg",
        "Sugarcane":"https://t4.ftcdn.net/jpg/03/08/44/23/360_F_308442378_RtDkP7kIcSVZY6Ve8JFUfZLB46fqMT6d.jpg",
        "Maize": "https://t3.ftcdn.net/jpg/05/43/33/90/360_F_543339060_47tywFrfEyj9NdrZEw0DVxDSnBPHw5Jn.jpg",
        "Papaya": "https://upload.wikimedia.org/wikipedia/commons/5/50/Papaya_Tree.jpg",
        "Sunflower": "https://upload.wikimedia.org/wikipedia/commons/4/40/Sunflower_sky_backdrop.jpg",
        "Cucumber": "https://images.unsplash.com/photo-1449300079323-02e209d9d3a6?fm=jpg&q=60&w=3000&ixlib=rb-4.1.0&ixid=M3wxMjA3fDB8MHxzZWFyY2h8M3x8Y3VjdW1iZXJ8ZW58MHx8MHx8fDA%3D",
        "Mustard": "https://c1.wallpaperflare.com/preview/937/734/467/rape-blossoms-inflorescence-oilseed-rape-yellow.jpg",
        "Peas": "https://media.istockphoto.com/id/1286010274/photo/fresh-green-peas-with-greens-and-pea-pods.jpg?s=612x612&w=0&k=20&c=8kANrF3rXaTHsxDKxR5ho3endxMSIjAVWNUJxICEJTI=",
        "Orange": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1f/Local_Orange_Variety_of_Kozan_-_Kozan_Yerli_Portakal_04.jpg/640px-Local_Orange_Variety_of_Kozan_-_Kozan_Yerli_Portakal_04.jpg",
        "Barley": "https://www.shutterstock.com/image-photo/barley-grain-wooden-background-raw-260nw-1667695252.jpg",
        "Onion": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/46/Onion_crop.jpg/640px-Onion_crop.jpg",
        "Potato": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/df/Solanum_tuberosum_15-p.bot-solana.tuber-24.jpg/640px-Solanum_tuberosum_15-p.bot-solana.tuber-24.jpg",
        "Grapes": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d9/Grapes%2C_Dry_Creek_Valley-7705.jpg/640px-Grapes%2C_Dry_Creek_Valley-7705.jpg",
    }
    return images.get(label, '/static/default.jpg')

# -----------------------
# AI Generation Functions
# -----------------------
def generate_farming_plan(crop, land, unit):
    plans = {
        # ================== FRUITS ==================
        "Mango": f"""
### 🥭 Mango Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Thrives in deep, well-drained loamy soils with pH 5.5-7.5
- Dig pits of 1m x 1m x 1m during summer
- Spacing: 10m x 10m for commercial varieties
- Fill pits with topsoil + 20 kg FYM + 2 kg bone meal + 100g MOP

**2. Planting Guide:**
- Best planting time: June to August (monsoon season)
- Use grafted plants of improved varieties
- Keep graft joint 15-20 cm above ground level
- Water immediately after planting

**3. Watering Schedule:**
- Young plants: Water every 3-4 days in summer
- Bearing trees: 4-5 irrigations during fruit development
- Critical stages: Flowering and fruit setting
- Avoid water stress during flowering

**4. Fertilization:**
- Year 1: 100g N, 50g P, 50g K per tree
- Increase gradually to 1kg N, 500g P, 500g K for mature trees
- Apply in two splits: pre-flowering and post-harvest
- Foliar spray of micronutrients (Zn, B) recommended

**5. Pest/Disease Management:**
- Mango hopper: Spray imidacloprid 0.3ml/lit
- Fruit fly: Use pheromone traps @ 5 traps/acre
- Powdery mildew: Wettable sulfur 2g/lit
- Anthracnose: Copper oxychloride 2.5g/lit

**6. Harvest:**
- Fruits ready in 3-5 months after flowering
- Harvest when shoulders develop and color changes
- Yield: 8-10 tonnes/acre from mature orchard
- Handle fruits carefully to avoid bruising
""",

        "Watermelon": f"""
### 🍉 Watermelon Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Prefers sandy loam with good drainage
- pH range: 6.0-7.0 optimal
- Prepare raised beds 60cm wide, 15cm high
- Apply 15-20 tons FYM/acre before planting

**2. Planting Guide:**
- Direct sowing: 2-3 seeds per hill
- Spacing: 2m x 1m between plants
- Seed rate: 1.5-2 kg/acre
- Best season: January-March or September-October

**3. Watering Schedule:**
- Irrigate immediately after sowing
- Critical stages: Vine growth and fruit development
- Reduce watering 1 week before harvest
- Drip irrigation recommended for water efficiency

**4. Fertilization:**
- Basal dose: 50kg N, 40kg P, 40kg K/acre
- Top dressing: 25kg N at vine growth stage
- Foliar spray: Boron and calcium for quality fruits
- Avoid excess nitrogen which reduces sweetness

**5. Pest/Disease Management:**
- Fruit fly: Use bait traps or neem-based pesticides
- Aphids: Spray imidacloprid 0.3ml/lit
- Powdery mildew: Sulfur-based fungicides
- Fusarium wilt: Crop rotation and resistant varieties

**6. Harvest:**
- Ready in 80-100 days after sowing
- Indicators: Drying of tendril, ground spot yellowing
- Thumping test: Dull hollow sound indicates maturity
- Yield: 20-25 tonnes/acre
""",

        "Tomato": f"""
### 🍅 Tomato Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Well-drained sandy loam with pH 6.0-7.0
- Prepare raised beds 15cm high, 1m wide
- Apply 20-25 tons FYM/acre + 2kg Trichoderma

**2. Planting Guide:**
- Transplant 25-30 day old seedlings
- Spacing: 60cm x 45cm for indeterminate varieties
- Planting time: June-July or October-November
- Use drip irrigation with mulching

**3. Watering Schedule:**
- Light irrigation immediately after transplanting
- Maintain soil moisture at 60-70% field capacity
- Critical stage: Flowering and fruit development
- Avoid water stress during fruit setting

**4. Fertilization:**
- Basal: 60kg N, 40kg P, 40kg K/acre
- Top dressing: 30kg N at 30 days after planting
- Calcium spray to prevent blossom end rot
- Micronutrients: Boron and zinc important

**5. Pest/Disease Management:**
- Fruit borer: NSKE 5% or spinosad 0.4ml/lit
- Whitefly: Yellow sticky traps @ 12/acre
- Early blight: Mancozeb 2g/lit
- TLCV: Resistant varieties and vector management

**6. Harvest:**
- First harvest: 60-70 days after transplanting
- Pick fruits at breaker stage for distant markets
- Harvest every 4-5 days interval
- Yield: 15-20 tonnes/acre
""",

        "Chili": f"""
### 🌶️ Chili Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Well-drained sandy loam, pH 6.5-7.5
- Prepare fine tilth by ploughing 2-3 times
- Apply 15-20 tons FYM/acre before planting

**2. Planting Guide:**
- Transplant 35-40 day old seedlings
- Spacing: 45cm x 45cm for hybrid varieties
- Best season: June-July for kharif crop
- Raised bed planting recommended

**3. Watering Schedule:**
- Light irrigation after transplanting
- Irrigation interval: 7-10 days in summer
- Critical stage: Flowering and fruit setting
- Avoid waterlogging conditions

**4. Fertilization:**
- Basal: 50kg N, 25kg P, 25kg K/acre
- Top dressing: 25kg N at flowering stage
- Foliar spray: 19:19:19 during fruit development
- Boron application for better fruit set

**5. Pest/Disease Management:**
- Thrips: Spray fipronil 1ml/lit or NSKE 5%
- Mites: Wettable sulfur 3g/lit
- Fruit rot: Copper oxychloride 2.5g/lit
- Die-back: Carbendazim 1g/lit

**6. Harvest:**
- First picking: 75-80 days after transplanting
- Harvest green chilies or ripe red as required
- Pick at 7-10 days interval
- Yield: 15-20 q dry chilies/acre
""",

        "Cotton": f"""
### 👕 Cotton Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Black cotton soil with good drainage
- Deep ploughing followed by 2-3 harrowings
- Apply 10-15 tons FYM/acre before sowing

**2. Planting Guide:**
- Sowing time: June-July with monsoon onset
- Spacing: 90cm x 60cm for hybrid varieties
- Seed rate: 1.5-2 kg/acre for Bt cotton
- Sowing depth: 4-5 cm

**3. Watering Schedule:**
- First irrigation: 40-45 days after sowing
- Critical stages: Square formation and boll development
- Total water requirement: 700-800mm
- Drip irrigation saves 40% water

**4. Fertilization:**
- Basal: 50kg N, 25kg P, 25kg K/acre
- Top dressing: 25kg N at square formation
- Second top dressing: 25kg N at flowering
- Zinc application important for cotton

**5. Pest/Disease Management:**
- Bollworms: Use Bt cotton varieties
- Whitefly: Spray acetamiprid 0.2g/lit
- Leaf hopper: Imidacloprid 0.3ml/lit
- Bacterial blight: Streptocycline 0.5g/lit

**6. Harvest:**
- First picking: 150-160 days after sowing
- Harvest when bolls fully open and dry
- Pick in 2-3 rounds at 15-day intervals
- Yield: 15-20 q/acre for hybrids
""",

        "Lychee": f"""
### 🍒 Lychee Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Deep, well-drained loamy soil, pH 5.5-7.0
- Pit size: 1m x 1m x 1m
- Spacing: 8-10m between plants
- Fill pits with soil + 20kg FYM + 1kg SSP

**2. Planting Guide:**
- Planting time: July-August during monsoon
- Use grafted plants of improved varieties
- Protect young plants from hot winds
- Mulching recommended for moisture retention

**3. Watering Schedule:**
- Regular irrigation during dry periods
- Critical stages: Flowering and fruit development
- Reduce watering after fruit set to improve quality
- Drip irrigation highly beneficial

**4. Fertilization:**
- Year 1: 200g N, 100g P, 100g K per plant
- Increase to 1kg N, 500g P, 500g K for mature trees
- Apply in two splits: pre-flowering and post-harvest
- Micronutrients: Zinc and boron important

**5. Pest/Disease Management:**
- Fruit borer: Bagging of fruit bunches
- Mites: Wettable sulfur 3g/lit
- Leaf curl: Dimethoate 1.5ml/lit
- Anthracnose: Copper fungicides

**6. Harvest:**
- Fruits ready in 4-5 years after planting
- Harvest when skin turns pink-red
- Yield: 80-100 kg/tree from mature plants
- Handle carefully to avoid browning
""",

        "Plums": f"""
### 🍑 Plum Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Well-drained loamy soil, pH 5.5-6.5
- Pit size: 60cm x 60cm x 60cm
- Spacing: 6m x 6m for standard varieties
- Add 10kg FYM + 500g SSP per pit

**2. Planting Guide:**
- Planting time: December-January (dormant season)
- Use grafted plants on suitable rootstock
- Plant in square or hexagonal system
- Stake young plants for support

**3. Watering Schedule:**
- Regular irrigation during summer months
- Critical stage: Fruit development period
- Reduce watering before harvest for better quality
- Winter irrigation important in dry areas

**4. Fertilization:**
- Young plants: 200g N, 100g P, 100g K per plant
- Bearing trees: 500g N, 250g P, 250g K per plant
- Apply full P, K and half N in December
- Remaining N after fruit set

**5. Pest/Disease Management:**
- Plum fruit moth: Carbaryl 2g/lit
- Aphids: Imidacloprid 0.3ml/lit
- Brown rot: Carbendazim 1g/lit
- Leaf curl: Copper oxychloride 3g/lit

**6. Harvest:**
- Fruits ready in 3-4 years after planting
- Harvest when fruits develop variety-specific color
- Pick in 2-3 rounds as fruits ripen
- Yield: 30-40 kg/tree from mature plants
""",

        "Cabbage": f"""
### 🥬 Cabbage Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Well-drained loamy soil, pH 6.0-6.5
- Prepare raised beds 15cm high
- Apply 15-20 tons FYM/acre before planting
- Soil should be rich in organic matter

**2. Planting Guide:**
- Transplant 30-35 day old seedlings
- Spacing: 45cm x 45cm for medium heads
- Planting time: August-September for winter crop
- Use healthy, vigorous seedlings

**3. Watering Schedule:**
- Light irrigation immediately after transplanting
- Maintain consistent moisture throughout growth
- Critical stage: Head formation period
- Avoid water stress which causes head cracking

**4. Fertilization:**
- Basal: 50kg N, 25kg P, 25kg K/acre
- Top dressing: 25kg N at 30 days after planting
- Second top dressing: 25kg N at head initiation
- Boron application prevents hollow stem

**5. Pest/Disease Management:**
- Diamond back moth: Spinosad 0.4ml/lit
- Aphids: Imidacloprid 0.3ml/lit
- Black rot: Streptocycline 0.5g/lit
- Club root: Lime application and crop rotation

**6. Harvest:**
- Ready in 80-100 days after transplanting
- Harvest when heads are firm and compact
- Cut heads with 2-3 wrapper leaves
- Yield: 25-30 tonnes/acre
""",

        "Carrot": f"""
### 🥕 Carrot Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Deep, loose sandy loam, stone-free
- pH range: 6.0-7.0 optimal
- Prepare fine tilth up to 30cm depth
- Apply 15-20 tons FYM/acre

**2. Planting Guide:**
- Direct sowing in raised beds
- Spacing: 30cm between rows, 5cm between plants
- Seed rate: 4-5 kg/acre
- Sowing time: August-October for winter crop

**3. Watering Schedule:**
- Light and frequent irrigation initially
- Maintain consistent moisture for smooth roots
- Critical stage: Root development period
- Avoid water stress which causes cracking

**4. Fertilization:**
- Basal: 25kg N, 20kg P, 15kg K/acre
- Top dressing: 25kg N at 30 days after sowing
- Potash important for root quality and color
- Avoid excess nitrogen which causes forking

**5. Pest/Disease Management:**
- Carrot fly: Neem cake application @ 250kg/acre
- Aphids: Spray imidacloprid 0.3ml/lit
- Leaf blight: Mancozeb 2g/lit
- Root knot nematode: Carbofuran 1kg/acre

**6. Harvest:**
- Ready in 100-120 days after sowing
- Harvest when roots reach marketable size
- Loosen soil before pulling roots
- Yield: 20-25 tonnes/acre
""",

        "Wheat": f"""
### 🌾 Wheat Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Well-drained loamy soil, pH 6.0-7.5
- Prepare fine seed bed with 2-3 ploughings
- Apply 10-15 tons FYM/acre before sowing
- Level the field properly for uniform irrigation

**2. Planting Guide:**
- Sowing time: November for timely sowing
- Seed rate: 40-45 kg/acre for normal varieties
- Spacing: 22.5cm between rows
- Sowing depth: 5-6 cm

**3. Watering Schedule:**
- First irrigation: 20-25 days after sowing (Crown root initiation)
- Second irrigation: 40-45 days (Tillering stage)
- Third irrigation: 60-65 days (Flowering)
- Fourth irrigation: 80-85 days (Grain filling)

**4. Fertilization:**
- Basal: 40kg N, 20kg P, 20kg K/acre
- First top dressing: 20kg N at first irrigation
- Second top dressing: 20kg N at second irrigation
- Zinc application important in deficient soils

**5. Pest/Disease Management:**
- Aphids: Imidacloprid 0.3ml/lit
- Termites: Chlorpyriphos dust @ 25kg/acre
- Rust: Propiconazole 1ml/lit
- Karnal bunt: Carbendazim seed treatment

**6. Harvest:**
- Harvest when grains hard and moisture 20-25%
- Timely harvesting prevents shattering
- Thresh immediately after harvesting
- Yield: 18-20 q/acre for irrigated conditions
""",

        "Jamun": f"""
### 🍇 Jamun Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Tolerant to various soils including clay
- Pit size: 1m x 1m x 1m
- Spacing: 10m x 10m for commercial planting
- Fill pits with soil + 20kg FYM + 1kg SSP

**2. Planting Guide:**
- Planting time: July-August during monsoon
- Use budded or grafted plants for early bearing
- Protect from hot winds in initial years
- Intercropping possible during initial 4-5 years

**3. Watering Schedule:**
- Regular irrigation during dry periods
- Critical stages: Flowering and fruit development
- Mature trees drought tolerant but need irrigation for good yield
- Basin irrigation method suitable

**4. Fertilization:**
- Young plants: 200g N, 100g P, 100g K per plant
- Bearing trees: 500g N, 250g P, 250g K per plant
- Apply in two splits: pre-flowering and post-harvest
- FYM application @ 10-15kg/tree annually

**5. Pest/Disease Management:**
- Fruit fly: Bait traps or bagging
- Leaf webber: Carbaryl 2g/lit
- Sooty mold: Spray starch solution 2%
- Minor pests generally not serious

**6. Harvest:**
- Fruits ready in 6-8 years after planting
- Harvest when fruits turn dark purple/black
- Yield: 80-100 kg/tree from mature plants
- Fruits have good market demand
""",

        "Rice": f"""
### 🌾 Rice Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Clay loam with good water retention capacity
- Puddle the field thoroughly before transplanting
- Level the field perfectly for uniform water depth
- Apply 10-12 tons FYM/acre

**2. Planting Guide:**
- Transplant 25-30 day old seedlings
- Spacing: 20cm x 15cm for high-yielding varieties
- Seed rate: 20-25 kg/acre for transplanting
- Planting time: June-July for kharif season

**3. Watering Schedule:**
- Maintain 2-5 cm standing water up to panicle initiation
- Critical stages: Tillering, panicle initiation, flowering
- Drain water 15 days before harvesting
- Alternate wetting and drying saves water

**4. Fertilization:**
- Basal: 40kg N, 20kg P, 20kg K/acre
- First top dressing: 20kg N at active tillering
- Second top dressing: 20kg N at panicle initiation
- Zinc application prevents khaira disease

**5. Pest/Disease Management:**
- Stem borer: Cartap hydrochloride 1kg/acre
- Brown plant hopper: Imidacloprid 0.3ml/lit
- Blast: Tricyclazole 0.5g/lit
- Bacterial leaf blight: Streptocycline 0.5g/lit

**6. Harvest:**
- Harvest when 80% grains turn yellow and hard
- Moisture content at harvest: 20-25%
- Thresh immediately after harvesting
- Yield: 25-30 q/acre for high-yielding varieties
""",

        "Banana": f"""
### 🍌 Banana Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Deep, well-drained loamy soil, pH 6.0-7.5
- Pit size: 60cm x 60cm x 60cm
- Spacing: 1.5m x 1.5m for dwarf varieties
- Add 10kg FYM + 250g neem cake per pit

**2. Planting Guide:**
- Use tissue culture plants or sword suckers
- Planting time: June-July for kharif planting
- Plant at correct depth: 15-20 cm
- Mulch heavily after planting

**3. Watering Schedule:**
- Critical crop requiring regular irrigation
- Irrigation interval: 7-8 days in summer, 10-12 days in winter
- Maintain soil moisture at field capacity
- Drip irrigation highly beneficial

**4. Fertilization:**
- Apply 200g N, 60g P, 200g K/plant in 6-7 splits
- First application: 30 days after planting
- Continue monthly applications up to flowering
- Micronutrients: Boron and zinc important

**5. Pest/Disease Management:**
- Sigatoka leaf spot: Mancozeb 2g/lit
- Panama wilt: Use resistant varieties
- Bunchy top: Use virus-free planting material
- Nematodes: Carbofuran 1kg/acre

**6. Harvest:**
- Ready in 11-12 months after planting
- Harvest when fingers are full but still green
- Bunch weight: 20-25 kg for dwarf varieties
- Yield: 40-50 tonnes/acre
""",

        "Sugarcane": f"""
### 🍬 Sugarcane Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Deep, well-drained loamy soil, pH 6.5-7.5
- Deep ploughing up to 30-40 cm depth
- Prepare ridges and furrows 90-120 cm apart
- Apply 25-30 tons FYM/acre before planting

**2. Planting Guide:**
- Use 3-budded setts from disease-free canes
- Planting time: February-March for adsali
- Spacing: 90cm between rows, setts end to end
- Seed rate: 25-30,000 setts/acre (about 2.5-3 tonnes)

**3. Watering Schedule:**
- First irrigation immediately after planting
- Critical stages: Germination, tillering, grand growth
- Total water requirement: 2000-2500mm
- Drip irrigation saves 30-40% water

**4. Fertilization:**
- Apply 120kg N, 60kg P, 60kg K/acre in splits
- Basal: Full P, K and 1/3 N at planting
- First top dressing: 1/3 N at 45 days
- Second top dressing: 1/3 N at 90 days

**5. Pest/Disease Management:**
- Early shoot borer: Carbofuran 1kg/acre at planting
- Pyrilla: Monocrotophos 1.5ml/lit
- Red rot: Use resistant varieties
- Smut: Hot water treatment of setts

**6. Harvest:**
- Ready in 12-14 months for adsali crop
- Harvest when canes mature (brix 18-20%)
- Cut at ground level, remove green tops
- Yield: 80-100 tonnes/acre
""",

        "Maize": f"""
### 🌽 Maize Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Well-drained sandy loam, pH 6.0-7.5
- Prepare fine tilth with 2-3 ploughings
- Apply 10-12 tons FYM/acre before sowing
- Ridge and furrow system recommended

**2. Planting Guide:**
- Sowing time: June-July for kharif, January for rabi
- Spacing: 60cm between rows, 20cm between plants
- Seed rate: 8-10 kg/acre for hybrid varieties
- Sowing depth: 3-5 cm

**3. Watering Schedule:**
- Critical stages: Knee-high, tasseling, silking, grain filling
- Irrigation interval: 8-10 days in summer
- Avoid water stress during flowering
- Total water requirement: 500-600mm

**4. Fertilization:**
- Apply 60kg N, 30kg P, 20kg K/acre
- Basal: Full P, K and 1/3 N at sowing
- First top dressing: 1/3 N at knee-high stage
- Second top dressing: 1/3 N at tasseling

**5. Pest/Disease Management:**
- Stem borer: Carbofuran 1kg/acre at sowing
- Fall armyworm: Spinosad 0.4ml/lit
- Turcicum leaf blight: Mancozeb 2g/lit
- Post-flowering stalk rot: Avoid waterlogging

**6. Harvest:**
- Harvest when grains hard and moisture 20-25%
- For green cobs: 65-75 days after sowing
- For grain: 100-110 days after sowing
- Yield: 25-30 q grain/acre for hybrids
""",

        "Papaya": f"""
### 🍈 Papaya Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Well-drained loamy soil, pH 6.5-7.0
- Pit size: 60cm x 60cm x 60cm
- Spacing: 1.8m x 1.8m for commercial planting
- Add 10kg FYM + 500g neem cake per pit

**2. Planting Guide:**
- Use tissue culture or hybrid seeds
- Planting time: June-July or September-October
- Plant 3 seedlings per pit, later retain one female
- Mulching with black polythene beneficial

**3. Watering Schedule:**
- Light irrigation immediately after planting
- Irrigation interval: 10-12 days in winter, 6-8 days in summer
- Critical stage: Flowering and fruit development
- Avoid waterlogging which causes root rot

**4. Fertilization:**
- Apply 200g N, 150g P, 200g K/plant/year in 6 splits
- First application: 30 days after planting
- Monthly applications up to flowering stage
- Micronutrients: Boron prevents畸形 fruits

**5. Pest/Disease Management:**
- Papaya ring spot virus: Use resistant varieties
- Fruit fly: Bagging or bait traps
- Red spider mite: Wettable sulfur 3g/lit
- Root rot: Drench with carbendazim 1g/lit

**6. Harvest:**
- First harvest: 8-10 months after planting
- Harvest when fruits develop yellow tinge
- Yield: 75-100 tonnes/acre from hybrid varieties
- Regular picking at 7-10 days interval
""",

        "Sunflower": f"""
### 🌻 Sunflower Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Well-drained loamy soil, pH 6.5-8.0
- Prepare fine seed bed with 2-3 ploughings
- Apply 8-10 tons FYM/acre before sowing
- Soil should be free from hard pan

**2. Planting Guide:**
- Sowing time: June-July for kharif, January for spring
- Spacing: 45cm between rows, 30cm between plants
- Seed rate: 4-5 kg/acre for hybrid varieties
- Sowing depth: 3-4 cm

**3. Watering Schedule:**
- Critical stages: Button, flowering, seed filling
- Irrigation interval: 12-15 days
- Avoid water stress during flowering
- One pre-sowing irrigation beneficial

**4. Fertilization:**
- Apply 40kg N, 30kg P, 20kg K/acre
- Basal: Full P, K and half N at sowing
- Top dressing: Remaining N at 30-35 days
- Boron application @ 10kg/acre important

**5. Pest/Disease Management:**
- Capitulum borer: Carbaryl 2g/lit at button stage
- Head borer: Spray during evening hours
- Alternaria blight: Mancozeb 2g/lit
- Rust: Sulfur-based fungicides

**6. Harvest:**
- Harvest when back of head turns yellow
- Moisture content at harvest: 20-25%
- Cut heads and dry in sun for 4-5 days
- Yield: 15-20 q/acre for hybrid varieties
""",

        "Cucumber": f"""
### 🥒 Cucumber Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Sandy loam rich in organic matter, pH 6.0-7.0
- Prepare raised beds 15cm high, 1m wide
- Apply 15-20 tons FYM/acre before planting
- Good drainage essential

**2. Planting Guide:**
- Direct sowing: 2-3 seeds per hill
- Spacing: 1.5m between rows, 60cm between hills
- Seed rate: 1.5-2 kg/acre
- Sowing time: February-March or June-July

**3. Watering Schedule:**
- Light irrigation immediately after sowing
- Critical stages: Flowering and fruit development
- Drip irrigation with mulching recommended
- Avoid water stress which causes bitter fruits

**4. Fertilization:**
- Basal: 30kg N, 20kg P, 20kg K/acre
- Top dressing: 15kg N at vine growth stage
- Second top dressing: 15kg N at first picking
- Foliar spray of micronutrients beneficial

**5. Pest/Disease Management:**
- Fruit fly: Bait traps or neem products
- Red pumpkin beetle: Carbaryl 2g/lit
- Powdery mildew: Sulfur-based fungicides
- Downy mildew: Metalaxyl 2g/lit

**6. Harvest:**
- First picking: 45-50 days after sowing
- Harvest when fruits are tender and green
- Pick regularly every 2-3 days
- Yield: 80-100 q/acre
""",

        "Mustard": f"""
### 🌿 Mustard Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Well-drained loamy soil, pH 6.5-8.0
- Prepare fine seed bed with 2-3 ploughings
- Apply 8-10 tons FYM/acre before sowing
- Field should be free from weeds

**2. Planting Guide:**
- Sowing time: October for timely sowing
- Spacing: 30cm between rows, 10cm between plants
- Seed rate: 3-4 kg/acre
- Sowing depth: 3-4 cm

**3. Watering Schedule:**
- First irrigation: 25-30 days after sowing
- Second irrigation: 55-60 days (flowering stage)
- Third irrigation: 75-80 days (pod development)
- Avoid irrigation at maturity stage

**4. Fertilization:**
- Apply 30kg N, 15kg P, 15kg K/acre
- Basal: Full P, K and half N at sowing
- Top dressing: Remaining N at first irrigation
- Sulfur application @ 20kg/acre important

**5. Pest/Disease Management:**
- Aphids: Imidacloprid 0.3ml/lit
- Sawfly: Dusting with methyl parathion 2%
- White rust: Mancozeb 2g/lit
- Alternaria blight: Carbendazim 1g/lit

**6. Harvest:**
- Harvest when pods turn yellow and seeds black
- Moisture content at harvest: 15-20%
- Thresh immediately after harvesting
- Yield: 10-12 q/acre for improved varieties
""",

        "Peas": f"""
### 🌱 Peas Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Well-drained loamy soil, pH 6.0-7.5
- Prepare fine tilth with 2-3 ploughings
- Apply 10-12 tons FYM/acre before sowing
- Ridge and furrow system for winter crop

**2. Planting Guide:**
- Sowing time: October-November for winter crop
- Spacing: 30cm between rows, 10cm between plants
- Seed rate: 20-25 kg/acre
- Inoculation with Rhizobium culture beneficial

**3. Watering Schedule:**
- First irrigation: 25-30 days after sowing
- Critical stages: Flowering and pod development
- Irrigation interval: 12-15 days in winter
- Avoid waterlogging conditions

**4. Fertilization:**
- Apply 20kg N, 40kg P, 40kg K/acre
- Basal: Full P, K and half N at sowing
- Top dressing: Remaining N at flowering
- Rhizobium inoculation reduces N requirement

**5. Pest/Disease Management:**
- Pod borer: Spinosad 0.4ml/lit
- Aphids: Imidacloprid 0.3ml/lit
- Powdery mildew: Sulfur-based fungicides
- Wilt: Crop rotation and resistant varieties

**6. Harvest:**
- For green peas: 60-70 days after sowing
- Harvest when pods are well-filled but still green
- For dry peas: 90-100 days after sowing
- Yield: 40-50 q green pods/acre
""",

        "Orange": f"""
### 🍊 Orange Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Well-drained sandy loam, pH 6.0-7.5
- Pit size: 1m x 1m x 1m
- Spacing: 6m x 6m for standard varieties
- Add 20kg FYM + 1kg SSP per pit

**2. Planting Guide:**
- Planting time: June-August during monsoon
- Use certified budded plants
- Plant with bud union 15-20 cm above ground
- Staking recommended for wind protection

**3. Watering Schedule:**
- Young plants: Water every 5-7 days
- Bearing trees: Irrigation at critical stages
- Critical stages: Flowering, fruit set, fruit development
- Drip irrigation highly beneficial

**4. Fertilization:**
- Year 1: 200g N, 100g P, 100g K per plant
- Increase to 600g N, 300g P, 300g K for mature trees
- Apply in three splits: Feb-Mar, Jun-Jul, Sep-Oct
- Micronutrients: Zinc, iron, manganese important

**5. Pest/Disease Management:**
- Citrus psylla: Imidacloprid 0.3ml/lit
- Leaf miner: Spray during new flush emergence
- Citrus canker: Copper-based bactericides
- Greening disease: Use disease-free plants

**6. Harvest:**
- Fruits ready in 3-4 years after planting
- Harvest when fruits develop orange color
- TSS should be 10-12% for good quality
- Yield: 40-50 kg/tree from mature plants
""",

        "Barley": f"""
### 🌾 Barley Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Well-drained loamy soil, pH 7.0-8.5
- Prepare fine seed bed with 2-3 ploughings
- Apply 8-10 tons FYM/acre before sowing
- Field leveling important for uniform irrigation

**2. Planting Guide:**
- Sowing time: October-November for timely sowing
- Spacing: 22.5cm between rows
- Seed rate: 35-40 kg/acre
- Sowing depth: 4-5 cm

**3. Watering Schedule:**
- First irrigation: 25-30 days after sowing
- Second irrigation: 50-55 days (Late jointing)
- Third irrigation: 70-75 days (Grain filling)
- Avoid irrigation after grain hardening

**4. Fertilization:**
- Apply 30kg N, 20kg P, 20kg K/acre
- Basal: Full P, K and half N at sowing
- Top dressing: Remaining N at first irrigation
- Zinc application in deficient soils

**5. Pest/Disease Management:**
- Aphids: Imidacloprid 0.3ml/lit
- Rust: Propiconazole 1ml/lit
- Loose smut: Carboxin seed treatment
- Strip disease: Use resistant varieties

**6. Harvest:**
- Harvest when grains hard and moisture 15-20%
- Timely harvesting prevents lodging and shattering
- Thresh immediately after harvesting
- Yield: 16-18 q/acre for irrigated conditions
""",

        "Onion": f"""
### 🧅 Onion Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Well-drained sandy loam, pH 6.0-7.5
- Prepare raised beds 15cm high, 1m wide
- Apply 15-20 tons FYM/acre before planting
- Soil should be rich in organic matter

**2. Planting Guide:**
- Transplant 45-50 day old seedlings
- Spacing: 15cm x 10cm for medium bulbs
- Planting time: November-December for rabi crop
- Use healthy, disease-free seedlings

**3. Watering Schedule:**
- Light irrigation immediately after transplanting
- Critical stages: Bulb initiation and development
- Reduce watering 15-20 days before harvest
- Drip irrigation with mulching recommended

**4. Fertilization:**
- Basal: 60kg N, 30kg P, 30kg K/acre
- First top dressing: 30kg N at 30 days
- Second top dressing: 30kg N at bulb initiation
- Sulfur application improves pungency

**5. Pest/Disease Management:**
- Thrips: Spray fipronil 1ml/lit or NSKE 5%
- Purple blotch: Mancozeb 2g/lit
- Stemphylium blight: Carbendazim 1g/lit
- Basal rot: Trichoderma seed treatment

**6. Harvest:**
- Harvest when tops fall and necks soften
- Proper curing essential for storage
- Yield: 25-30 tonnes/acre for improved varieties
- Store in well-ventilated conditions
""",

        "Potato": f"""
### 🥔 Potato Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Well-drained sandy loam, pH 5.0-6.5
- Prepare loose tilth up to 20-25 cm depth
- Apply 20-25 tons FYM/acre before planting
- Ridge and furrow system recommended

**2. Planting Guide:**
- Use certified disease-free seed tubers
- Spacing: 60cm between rows, 20cm between plants
- Seed rate: 15-20 q/acre depending on size
- Planting time: October for main crop

**3. Watering Schedule:**
- First irrigation: 7-10 days after planting
- Critical stages: Tuber initiation and development
- Maintain soil moisture at 60-70% field capacity
- Stop irrigation 10-15 days before harvest

**4. Fertilization:**
- Apply 80kg N, 40kg P, 40kg K/acre
- Basal: Full P, K and half N at planting
- Top dressing: Remaining N at earthing up
- Boron and zinc application beneficial

**5. Pest/Disease Management:**
- Colorado potato beetle: Carbaryl 2g/lit
- Aphids: Imidacloprid 0.3ml/lit
- Late blight: Mancozeb 2g/lit as preventive
- Black scurf: Carbendazim seed treatment

**6. Harvest:**
- Harvest when vines dry and skins set properly
- Dig carefully to avoid tuber injury
- Proper curing before storage essential
- Yield: 25-30 tonnes/acre for improved varieties
""",

        "Grapes": f"""
### 🍇 Grape Farming Plan for {land} {unit}

**1. Soil Preparation:**
- Well-drained sandy loam, pH 6.5-8.0
- Pit size: 60cm x 60cm x 60cm
- Spacing: 3m x 2m for commercial planting
- Add 20kg FYM + 1kg SSP per pit

**2. Planting Guide:**
- Planting time: December-January (dormant season)
- Use grafted plants on suitable rootstock
- Train on bower, telephone or head system
- Pruning essential for quality production

**3. Watering Schedule:**
- Critical stages: Bud break, berry development
- Drip irrigation highly recommended
- Reduce watering before harvest for better quality
- Avoid water stress during berry growth

**4. Fertilization:**
- Apply 100g N, 50g P, 100g K/vine in splits
- Apply 50% after pruning, 25% at fruit set, 25% at veraison
- Micronutrients: Boron and zinc important
- Soil application of FYM @ 10kg/vine annually

**5. Pest/Disease Management:**
- Thrips: Spray fipronil 1ml/lit
- Mealybug: Chlorpyriphos 2ml/lit
- Powdery mildew: Sulfur-based fungicides
- Anthracnose: Copper oxychloride 3g/lit

**6. Harvest:**
- First harvest: 2-3 years after planting
- Harvest when berries reach desired sugar level
- TSS should be 18-20% for table purpose
- Yield: 20-25 kg/vine from mature plants
"""
    }
    
    return plans.get(crop, f"""
### Farming Plan for {crop} on {land} {unit}

**Note:** Specific farming plan for {crop} is currently being developed. 
Please consult local agricultural experts for detailed cultivation practices.

**General Guidelines:**
- Soil: Well-drained loamy soil with good organic matter
- Climate: Suitable for the current season selected
- Irrigation: Regular watering based on crop requirements
- Pest Management: Integrated pest management approach recommended
- Harvest: Follow standard harvesting practices for the crop type

For detailed information, please contact your nearest agriculture extension office.
""")

# Add this function to your existing Flask app
def get_farming_plan(crop, land, unit):
    return generate_farming_plan(crop, land, unit).format(land=land, unit=unit),
    
    return plans.get(crop, _("No farming plan available for {crop}.").format(crop=crop))

def generate_health_info(crop):
    health_info = {
        "Mango": _("Rich in vitamins A, C, and fiber. Boosts immunity and aids digestion."),
        "Watermelon": _("High water content, rich in vitamins A and C. Hydrates and provides antioxidants."),
        # Add other crops as needed
    }
    return health_info.get(crop, _("Health information not available for this crop."))

# -----------------------
# Video/Audio Content for Health Page
# -----------------------
def get_crop_videos(crop):
    """Return video URLs and descriptions for crop growth explanations"""
    videos = {
        "Tomato": {
            "video_url": "https://www.youtube.com/embed/FVLw2gGcn_I",
            "title": _("Tomato Growth Stages"),
            "description": _("Learn about tomato plant development from seed to harvest"),
            "duration": "5:30"
        },
        "Carrot": {
            "video_url": "https://www.youtube.com/embed/0Kqttsr-_s4", 
            "title": _("Carrot Growing Guide"),
            "description": _("Complete guide to growing carrots in your garden"),
            "duration": "4:15"
        },
        "Cabbage": {
            "video_url": "https://www.youtube.com/embed/9M0yU4I2X_c",
            "title": _("Cabbage Cultivation"),
            "description": _("How to grow healthy cabbage plants"),
            "duration": "6:20"
        },
        "Potato": {
            "video_url": "https://www.youtube.com/embed/YB8F0a39ARM",
            "title": _("Potato Farming Techniques"),
            "description": _("Modern potato cultivation methods"),
            "duration": "7:45"
        },
        "Onion": {
            "video_url": "https://www.youtube.com/embed/8W_5MBK4g4k",
            "title": _("Onion Growing Complete Guide"),
            "description": _("From planting to harvesting onions"),
            "duration": "5:10"
        },
        "Cucumber": {
            "video_url": "https://www.youtube.com/embed/7rRkO8sZ_3U",
            "title": _("Cucumber Vertical Farming"),
            "description": _("Space-efficient cucumber growing methods"),
            "duration": "4:55"
        },
        "Mango": {
            "video_url": "https://www.youtube.com/embed/3ZTeVq4Q0_I",
            "title": _("Mango Orchard Management"),
            "description": _("Commercial mango cultivation techniques"),
            "duration": "8:30"
        },
        "Banana": {
            "video_url": "https://www.youtube.com/embed/nGj_2WlBtpA",
            "title": _("Banana Plantation Guide"),
            "description": _("Complete banana farming process"),
            "duration": "6:45"
        }
    }
    return videos.get(crop, {
        "video_url": "https://www.youtube.com/embed/FVLw2gGcn_I",
        "title": _("General Crop Growth"),
        "description": _("Learn about general vegetable and fruit cultivation"),
        "duration": "5:00"
    })

def get_audio_explanations(crop):
    """Return audio explanations for crop health benefits"""
    audio_files = {
        "Tomato": {
            "audio_url": "/static/audio/tomato-health.mp3",
            "transcript": _("Tomatoes are rich in lycopene, vitamin C, and potassium. They support heart health and provide antioxidant benefits.")
        },
        "Carrot": {
            "audio_url": "/static/audio/carrot-health.mp3", 
            "transcript": _("Carrots are excellent sources of beta-carotene, fiber, and vitamin A. They promote eye health and improve digestion.")
        },
        "Cabbage": {
            "audio_url": "/static/audio/cabbage-health.mp3",
            "transcript": _("Cabbage contains vitamin K, vitamin C, and fiber. It supports digestion and has anti-inflammatory properties.")
        }
    }
    return audio_files.get(crop, {
        "audio_url": "/static/audio/general-health.mp3",
        "transcript": _("This crop provides essential nutrients and vitamins for maintaining good health.")
    })

# -----------------------
# Routes
# -----------------------
@app.route("/home")
@login_required
def home():
    return render_template("home.html")

@app.route("/dashboard")
@login_required
def dashboard():
    dashboard_data = {
        'total_predictions': 150,
        'most_popular_crop': 'Tomato',
        'success_rate': 89,
        'recent_activity': [
            {'user': 'User1', 'crop': 'Mango', 'time': '2 hours ago'},
            {'user': 'User2', 'crop': 'Rice', 'time': '4 hours ago'}
        ]
    }
    return render_template("dashboard.html", data=dashboard_data)

@app.route("/farming")
@login_required
def farming():
    return render_template("farming.html")

@app.route("/health")
@login_required
def health():
    return render_template("health.html")

@app.route("/market")
@login_required
def market():
    return render_template("market.html")

@app.route("/predict", methods=["POST"])
def predict():
    req = request.get_json()
    season = req['season']
    if season == 'all':
        recs = []
        representative_inputs = [
            ('summer', random.choice(SOILS), random.uniform(30, 40), random.uniform(6.0, 7.0), random.choice(IRRIGS)),
            ('winter', random.choice(SOILS), random.uniform(10, 20), random.uniform(6.0, 7.0), random.choice(IRRIGS)),
            ('rainy', random.choice(SOILS), random.uniform(20, 30), random.uniform(6.0, 7.0), 'rainfed')
        ]
        
        predicted_labels = []
        for inp in representative_inputs:
            x = encode_single(inp[0], inp[1], inp[2], inp[3], inp[4])
            pred = clf.predict(x)[0]
            if pred not in predicted_labels:
                predicted_labels.append(pred)

        for label in predicted_labels[:3]:
            recs.append({
                'label': label,
                'confidence': 0,
                'info': details_for_label(label, req['land'], req['unit']),
                'image': image_for_label(label)
            })
        return jsonify({'recommendations': recs})
    
    x = encode_single(season, req['soil'], float(req['temp']), float(req['ph']), req['irrig'])
    probs = clf.predict_proba(x)[0]; labels = clf.classes_
    pairs = sorted(zip(labels, probs), key=lambda t: t[1], reverse=True)
    recs = [{'label': l,'confidence': round(float(p)*100,1),'info': details_for_label(l, req['land'], req['unit']),'image': image_for_label(l)} for l,p in pairs[:3]]
    return jsonify({'recommendations': recs})

@app.route("/get_farming_plan", methods=["POST"])
def get_farming_plan_route():
    req = request.get_json()
    crop = req['crop']
    land = req['land']
    unit = req['unit']
    plan = generate_farming_plan(crop, land, unit)
    return jsonify({'plan': plan})

@app.route("/get_health_info", methods=["POST"])
def get_health_info_route():
    req = request.get_json()
    crop = req['crop']
    info = generate_health_info(crop)
    videos = get_crop_videos(crop)
    audio = get_audio_explanations(crop)
    return jsonify({
        'health_info': info,
        'videos': videos,
        'audio': audio
    })

@app.route("/get_crop_videos", methods=["POST"])
def get_crop_videos_route():
    req = request.get_json()
    crop = req['crop']
    videos = get_crop_videos(crop)
    return jsonify({'videos': videos})

@app.route("/get_audio_explanations", methods=["POST"])
def get_audio_explanations_route():
    req = request.get_json()
    crop = req['crop']
    audio = get_audio_explanations(crop)
    return jsonify({'audio': audio})

if __name__ == "__main__":
    app.run(debug=True)