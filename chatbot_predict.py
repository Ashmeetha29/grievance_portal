import re
import joblib

MODEL_PATH = "grievance_classifier.pkl"
VECT_PATH = "tfidf_vectorizer.pkl"

def clean_text(text):
    text = str(text).lower().strip()
    text = re.sub(r'[^a-zA-Z\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F\u0980-\u09FF ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

def norm(s: str) -> str:
    return ' ' + s.lower().strip() + ' '

def rule_override(text: str, pred: str) -> str:
    t = norm(text)

    drainage_terms = [
        # English
        'sewage','sewer','sewerage','drain','drainage','storm water drain','manhole',
        'blocked drain','overflowing drain','clogged drain','drain choke','drain choked',
        'stagnant sewage','stagnant drain','open drain','gutter',
        # Hindi
        'सीवेज','सीवर','नाली','नाला','नाली जाम','नाली बंद','गटर','मैनहोल',
        'मच्छर का प्रजनन','मलेरिया का प्रजनन','डेंगू के मच्छर',
        # Tamil
        'மலிநீர்','நீரோடை','வடிகால்','வடிகால் அடைப்பு','வடிகால் அடைந்தது','மேன் ஹோல்',
        'மரிந்த நீர்','நீரோட்டம் தடம்','குட்டர்',
        # Telugu
        'కాల్వ','కాలువ','డ్రెయిన్','డ్రెయినేజ్','డ్రెయిన్ మూసుకుపోయింది','డ్రెయిన్ ఓవర్ ఫ్లో',
        'మ్యాన్‌హోల్','మలిన జలం','కాలుష్యం','దోమల పెంపకం','దోమల ప్రজনనం',
        # Bengali
        'পয়ঃ','পয়ঃনিষ্কাশন','নালা','ড্রেন','ওভারফ্লো ড্রেন','ড্রেন বন্ধ',
        'ম্যনহোল','নর্দমা','জমে থাকা নর্দমা','মশার প্রজনন'
    ]
    if any(w in t for w in drainage_terms):
        return 'drainage'

    electricity_terms = [
        # English
        'streetlight','street light','lamp post','lamp-post','light pole','bulb',
        'transformer','electric pole','electricity pole','wire snapped','live wire',
        'power line','line down','pole fallen','power outage','no power','blackout',
        'load shedding','loadshedding','power cut','power-cut',
        # Hindi
        'बिजली','करंट','पावर कट','लोड शेडिंग','बिजली नहीं','करंट नहीं','लाइट नहीं',
        'स्ट्रीटलाइट','सड़क बत्ती','ट्रांसफॉर्मर','तार टूटी',
        # Tamil
        'மின்சாரம்','மின்தடை','பவர் கட்','லைட் போய்விட்டது','ஸ்ட்ரீட் லைட்','விளக்கு கம்பம்',
        'டிரான்ஸ்ஃபார்மர்','மின் கம்பம்','கம்பம் விழுந்தது',
        # Telugu (expanded colloquials/variants)
        'కరెంట్','కరెంట్ లేదు','కరెంట్ కట్','కరెంట్ కోత','విద్యుత్','విద్యుత్ కోత',
        'పవర్','పవర్ కట్','పవర్‌కట్','పవర్ లేదు','ప్రస్తుత కట్','ప్రస్తుత కోత',
        'లోడ్ షెడింగ్','లోడ్‌షెడింగ్','స్ట్రీట్ లైట్','లైట్ పోయింది','ట్రాన్స్‌ఫార్మర్',
        'ఎలక్ట్రిక్ పోలే','ఇలెక్ట్రిక్ పోలే','పోల్ పడిపోయింది','వైర్ తెగింది',
        # Bengali
        'বিদ্যুৎ','বিদ্যুৎ নেই','কারেন্ট','কারেন্ট নেই','বৈদ্যুতিক','পাওয়ার কাট',
        'পাওয়ারকাট','লোডশেডিং','লোড শেডিং','স্ট্রিটলাইট','স্ট্রিট লাইট',
        'ট্রান্সফরমার','তার ছিঁড়ে গেছে','পোল পড়েছে'
    ]
    if any(w in t for w in electricity_terms):
        return 'electricity'

    road_terms = [
        # English
        'pothole','pot hole','potholes','speed breaker','speed-breaker','speed hump',
        'unfinished road work','delayed road work','road work pending','road works',
        'encroachment','encroachments','obstruction','obstructions',
        'footpath','sidewalk','crosswalk','zebra crossing','traffic signal',
        'road dug up','asphalt','tar road','median broken','lane marking missing',
        # Hindi
        'गड्ढा','गड्ढे','स्पीड ब्रेकर','अधूरा सड़क काम','रोडवर्क चल रहा',
        'अतिक्रमण','बाधा','फुटपाथ','ज़ेब्रा क्रॉसिंग','ट्रैफिक सिग्नल',
        'सड़क खुदी','टार रोड',
        # Tamil
        'சாலை','குழி','குழிகள்','வேகம் தடை','வேகத்தடை','அதிக்ரமிப்பு','தடைகள்',
        'நடைபாதை','ஜீப்ரா கடவை','சிக்னல் வேலை செய்யவில்லை','சாலை அமைப்பு தாமதம்',
        # Telugu
        'రోడు','గుంత','గుంతలు','స్పీడ్ బ్రేకర్','అడ్డంకి','ఎంక్రోచ్‌మెంట్',
        'ఫుట్‌పాత్','జీబ్రా క్రాసింగ్','ట్రాఫిక్ సిగ్నల్','రోడ్ వర్క్ పెండింగ్',
        # Bengali
        'রাস্তা','গর্ত','স্পিড ব্রেকার','অবৈধ দখল','বাধা','ফুটপাত',
        'জেব্রা ক্রসিং','ট্রাফিক সিগন্যাল','রোড ওয়ার্ক চলছে','রাস্তা খোঁড়া'
    ]
    if any(w in t for w in road_terms):
        return 'road'

    sanitation_terms = [
        # English
        'garbage','trash','waste','dustbin','bin','garbage not collected',
        'overflowing garbage','bad odor','bad odour','foul smell','stink',
        'unhygienic','unclean','dirty','sweeping not done','street not cleaned',
        'mosquito','mosquitoes','flies','fly','vector','stench',
        # Hindi
        'कचरा','कचरा नहीं उठाया','कूड़ेदान','दुर्गंध','गंदगी','साफ सफाई नहीं',
        'मच्छर','मक्खी','बदबू',
        # Tamil
        'குப்பை','குப்பைத்தொட்டி','குப்பை எடுக்கவில்லை','துர்நாற்றம்','அழுக்கு',
        'துப்புரவு செய்யவில்லை','தூசிதூசி','கொசு','ஈ',
        # Telugu
        'చెత్త','చెత్త బుట్ట','చెత్త తీసుకుపోలేదు','దుర్వాసన','అశుభం',
        'శుభ్రం చేయలేదు','దోమలు','ఈగలు','దుర్గంధం',
        # Bengali
        'আবর্জনা','ডাস্টবিন','আবর্জনা তোলা হয়নি','দুর্গন্ধ','অস্বচ্ছতা',
        'পরিষ্কার করা হয়নি','মশা','মাছি','দুর্বাসনা'
    ]
    if any(w in t for w in sanitation_terms):
        return 'sanitation'

    water_terms = [
        # English
        'water','potable water','drinking water','pipe','pipeline','tap',
        'leak','leakage','leaking','burst','water supply','no water',
        'low water','low pressure','meter','tank','contaminated water',
        'dirty water','smelly water','muddy water',
        # Hindi
        'पानी','पेयजल','नल','पाइप','लीकेज','पानी सप्लाई','पानी नहीं',
        'कम दबाव','गंदा पानी','दुर्गंधयुक्त पानी','मटमैला पानी','मीटर',
        # Tamil
        'தண்ணீர்','குடிநீர்','குழாய்','லைன்','அறுவை','சிந்தல்','சிலேகு',
        'தண்ணீர் வரவில்லை','அழுத்தம் குறைவு','அழுக்கு தண்ணீர்','நாற்றமுள்ள தண்ணீர்','மட்டி தண்ணீர்','மீட்டர்',
        # Telugu
        'నీరు','తాగునీరు','పైప్','పైపులైన్','ట్యాప్','లీక్','లీకేజీ','లీక్ అవుతోంది',
        'నీటి సరఫరా','నీరు లేదు','పీడనం తక్కువ','కలుషిత నీరు','దుర్వాసన నీరు','మట్టి నీరు','మీటర్','ట్యాంక్',
        # Bengali
        'পানি','পানীয় জল','নল','পাইপ','লিক','লিকেজ','জল সরবরাহ',
        'জল নেই','চাপ কম','দূষিত জল','দুর্গন্ধযুক্ত জল','কাঁদামাটির জল','মিটার','ট্যাংক'
    ]
    if any(w in t for w in water_terms):
        return 'water'

    return pred

def load_vectorizer(path):
    obj = joblib.load(path)
    if isinstance(obj, dict):
        if 'word_vect' in obj and 'char_vect' in obj:
            return obj
        for v in obj.values():
            if hasattr(v, 'transform'):
                return v
        raise TypeError("Vectorizer dict missing transform-capable object.")
    return obj

def main():
    print("Multilingual Grievance Chatbot")
    print("Type your issue (or 'quit' to exit).")

    model = joblib.load(MODEL_PATH)
    vect_obj = load_vectorizer(VECT_PATH)
    use_stacked = isinstance(vect_obj, dict) and ('word_vect' in vect_obj and 'char_vect' in vect_obj)
    if use_stacked:
        from scipy.sparse import hstack
        word_vect = vect_obj['word_vect']
        char_vect = vect_obj['char_vect']

    while True:
        user_text = input("\nIssue: ").strip()
        if not user_text:
            print("Please type something.")
            continue
        if user_text.lower() in {"q","quit","exit"}:
            print("Goodbye!")
            break

        cleaned = clean_text(user_text)
        if use_stacked:
            Xw = word_vect.transform([cleaned])
            Xc = char_vect.transform([cleaned])
            from scipy.sparse import hstack
            X = hstack([Xw, Xc])
        else:
            X = vect_obj.transform([cleaned])

        model_pred = model.predict(X)[0]
        final_pred = rule_override(user_text, model_pred)
        print(f"Predicted label: {final_pred}")

if __name__ == "__main__":
    main()
