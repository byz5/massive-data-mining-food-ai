import json, re
from itertools import combinations
import numpy as np, torch
from transformers import CLIPModel, CLIPTokenizerFast
from common import *

ING = {
"apple_pie": ["baked fruit filling","cinnamon","golden pastry crust","lattice top","warm dessert"],
"baby_back_ribs": ["glazed meat on the bone","barbecue sauce","charred edges","tender meat","sticky glaze"],
"baklava": ["layered filo pastry","chopped nuts","honey syrup","diamond-shaped pieces","sweet dessert"],
"beef_carpaccio": ["paper-thin raw slices","olive oil","shaved hard dairy","arugula","black pepper"],
"beef_tartare": ["finely minced raw meat","golden yolk","capers","mustard","shallots"],
"beet_salad": ["magenta slices","crumbled white topping","walnuts","greens","vinaigrette"],
"beignets": ["square fried dough","powdered sugar","pillowy","golden","dessert pastry"],
"bibimbap": ["stone bowl","mixed vegetables","gochujang","fried yolk","sesame seeds"],
"bread_pudding": ["soft baked custard","raisins","cinnamon","caramel sauce","warm dessert"],
"breakfast_burrito": ["folded tortilla","salsa","potatoes","sausage","morning meal"],
"bruschetta": ["toasted slices","diced tomatoes","basil","olive oil","balsamic"],
"caesar_salad": ["romaine lettuce","crunchy croutons","shaved hard dairy","tangy dressing","lemon"],
"cannoli": ["crisp fried pastry tube","sweet ricotta filling","chopped pistachios","powdered sugar","dessert"],
"caprese_salad": ["sliced tomato","fresh basil","white mozzarella","olive oil","balsamic drizzle"],
"carrot_cake": ["spiced sponge","frosting","walnuts","orange flecks","layered dessert"],
"ceviche": ["citrus-marinated seafood","lime juice","cilantro","purple slivers","chili"],
"cheesecake": ["dense creamy dessert","graham crust","berry topping","smooth slice","sweet"],
"cheese_plate": ["assorted wedges","crackers","grapes","nuts","honey"],
"chicken_curry": ["spiced orange gravy","tender pieces","cilantro","aromatic","served with naan"],
"chicken_quesadilla": ["folded tortilla","melted stretchy filling","grilled","salsa","tangy dip"],
"chicken_wings": ["bone-in pieces","spicy glaze","crispy skin","dipping sauce","celery sticks"],
"chocolate_cake": ["dark sponge","glossy frosting","layered dessert","rich","sweet"],
"chocolate_mousse": ["airy dark dessert","glass cup","whipped topping","smooth","sweet"],
"churros": ["ridged fried dough sticks","cinnamon sugar","dipping sauce","crunchy","golden"],
"clam_chowder": ["thick white broth","diced potatoes","hollowed round loaf","shellfish pieces","herbs"],
"club_sandwich": ["triple-decker stack","toasted slices","turkey","bacon","toothpicks"],
"crab_cakes": ["golden patties","shellfish meat","breadcrumb crust","lemon wedge","remoulade"],
"creme_brulee": ["custard","hard caramelized sugar top","ramekin","vanilla","smooth"],
"croque_madame": ["toasted ham stack","melted white sauce","runny yolk on top","golden crust","fork and knife"],
"cup_cakes": ["small paper-wrapped sponge","swirled frosting","sprinkles","sweet","individual treats"],
"deviled_eggs": ["halved white ovals","piped yellow filling","paprika","appetizer","smooth"],
"donuts": ["round with a hole","glazed","sprinkles","sweet","soft"],
"dumplings": ["pleated dough pockets","steamed","savory filling","dipping sauce","small"],
"edamame": ["green pods","salted","steamed","small beans","appetizer"],
"eggs_benedict": ["poached yolk","hollandaise","english muffin","canadian bacon","morning meal"],
"escargots": ["buttery herb sauce","shells","small bites","dish with indentations","parsley"],
"falafel": ["fried chickpea balls","green interior","tahini","pita","herbs"],
"filet_mignon": ["thick tender cut","seared crust","pink center","butter","served with vegetables"],
"fish_and_chips": ["battered fillet","thick-cut potatoes","tartar sauce","lemon wedge","golden crispy"],
"foie_gras": ["smooth rich pate","seared slice","toasted brioche","fig jam","luxury"],
"french_fries": ["golden potato sticks","salted","crispy","ketchup","paper cone"],
"french_onion_soup": ["brown broth","melted topping bubbling","crouton","crock","caramelized"],
"french_toast": ["golden soaked slices","syrup","powdered sugar","berries","morning meal"],
"fried_calamari": ["crispy battered pieces","lemon wedge","marinara dip","seafood","appetizer"],
"fried_rice": ["wok-tossed grains","diced vegetables","soy sauce","peas","scallions"],
"frozen_yogurt": ["swirled soft-serve","cold dessert","fruit toppings","small cup","smooth"],
"garlic_bread": ["toasted baguette","melted butter","parsley","golden","crispy edges"],
"gnocchi": ["small pillowy potato pieces","pesto or tomato sauce","parmesan","herbs","pasta-like"],
"greek_salad": ["cucumber","olives","feta","tomato wedges","oregano"],
"grilled_cheese_sandwich": ["golden toasted slices","gooey filling","butter","pressed","crispy"],
"grilled_salmon": ["pink fillet","char marks","lemon","herbs","served with vegetables"],
"guacamole": ["mashed green avocado","lime","cilantro","chunky","tortilla crisps"],
"gyoza": ["pan-seared crescent pockets","crispy bottom","thin wrapper","dipping sauce","savory filling"],
"hamburger": ["ground meat patty","sesame bun","lettuce and tomato","pickles","stacked"],
"hot_and_sour_soup": ["thick dark broth","tofu","mushrooms","spicy tangy","bowl"],
"hot_dog": ["sausage in a bun","mustard","ketchup","street food","elongated"],
"huevos_rancheros": ["tortilla base","red salsa","beans","sunny yolks","morning meal"],
"hummus": ["smooth beige dip","olive oil swirl","chickpeas","paprika","pita"],
"ice_cream": ["scoop","cold dessert","cone or cup","sweet","melting"],
"lasagna": ["layered pasta","meat sauce","baked","melted topping","square slice"],
"lobster_bisque": ["smooth orange broth","creamy","shellfish","herbs","bowl"],
"lobster_roll_sandwich": ["buttered split bun","chilled shellfish chunks","mayonnaise","chives","lemon"],
"macaroni_and_cheese": ["elbow pasta","gooey orange sauce","baked crumb top","comfort food","creamy"],
"macarons": ["pastel meringue shells","smooth filling","small","delicate","sweet"],
"miso_soup": ["light broth","tofu cubes","green flakes","scallions","small bowl"],
"mussels": ["black shells","steamed in broth","white wine","parsley","pot"],
"nachos": ["triangular crisps","melted topping","jalapenos","salsa","piled high"],
"omelette": ["folded golden pocket","fluffy","herbs","filling","morning meal"],
"onion_rings": ["battered circles","deep fried","crunchy","dipping sauce","golden"],
"oysters": ["half shells","lemon","raw","briny","mignonette"],
"pad_thai": ["stir-fried flat noodles","peanuts","bean sprouts","lime wedge","tangy"],
"paella": ["saffron yellow grains","wide shallow pan","mixed seafood","peas","lemon"],
"pancakes": ["stacked fluffy rounds","syrup","butter pat","berries","morning meal"],
"panna_cotta": ["wobbly smooth dessert","berry sauce","vanilla","molded","chilled"],
"peking_duck": ["crispy lacquered skin","thin wrappers","hoisin","scallion","sliced"],
"pho": ["clear aromatic broth","thin noodles","herbs","bean sprouts","lime"],
"pizza": ["round flat dough","tomato sauce","melted topping","baked crust","sliced into wedges"],
"pork_chop": ["thick cut meat","seared","bone","herb butter","served with sides"],
"poutine": ["potato sticks","brown gravy","squeaky curds","hot","comfort food"],
"prime_rib": ["thick roasted slice","pink center","au jus","herb crust","carved"],
"pulled_pork_sandwich": ["shredded smoky meat","soft bun","barbecue sauce","coleslaw","messy"],
"ramen": ["wavy noodles","rich broth","soft yolk","scallions","bowl"],
"ravioli": ["stuffed pasta squares","sauce","parmesan","basil","filled"],
"red_velvet_cake": ["crimson sponge","white frosting","layered dessert","crumbs","sweet"],
"risotto": ["creamy short grains","parmesan","slow-cooked","savory","herbs"],
"samosa": ["triangular fried pastry","spiced potato filling","chutney","crispy","golden"],
"sashimi": ["raw slices","neatly arranged","soy sauce","wasabi","daikon"],
"scallops": ["seared round discs","golden crust","butter sauce","herbs","seafood"],
"seaweed_salad": ["bright green strands","sesame","glossy","marinated","small bowl"],
"shrimp_and_grits": ["pink curled seafood","creamy corn porridge","gravy","scallions","bowl"],
"spaghetti_bolognese": ["long strands","meat sauce","parmesan","twirled","red"],
"spaghetti_carbonara": ["long strands","glossy sauce","crispy cured bits","black pepper","parmesan"],
"spring_rolls": ["thin crispy wrapper","vegetable filling","dipping sauce","golden","cylindrical"],
"steak": ["seared crust","sliced","pink center","grill marks","served with sides"],
"strawberry_shortcake": ["red berries","whipped topping","soft biscuit","layered","sweet"],
"sushi": ["vinegared grains","raw slices","dark wrapper","soy sauce","wasabi"],
"tacos": ["folded tortilla","seasoned filling","salsa","cilantro","lime wedge"],
"takoyaki": ["golden batter balls","drizzled sauce","bonito flakes","mayonnaise","street food"],
"tiramisu": ["layered dessert","coffee-soaked","cocoa dusting","mascarpone","squares"],
"tuna_tartare": ["diced raw cubes","avocado","sesame","soy dressing","appetizer"],
"waffles": ["grid pattern","golden crisp","syrup","butter","berries"],
}
VOCAB = ["tomato sauce","melted cheese","crispy batter","fried coating","fresh lettuce","leafy greens",
"grilled meat","charred grill marks","creamy sauce","whipped topping","powdered sugar","caramelized sugar",
"fresh berries","sliced fruit","pastry crust","flaky pastry","layered dessert","frosting","sprinkles",
"noodles","pasta","broth","bowl of liquid","steamed bun","wrapped in dough","shredded meat","ground meat",
"raw fish","seared fish","shellfish","pickled vegetables","herbs","avocado","beans","corn tortilla",
"flatbread","toasted slices","bun","sesame seeds","sauce drizzle","gravy","melted butter","olive oil",
"lemon wedge","peppers","mushrooms","spinach","potatoes","sliced tomato","cucumber","olives","nuts",
"honey syrup","custard","gooey topping","served on a plate","served in a bowl","served on a skewer",
"eaten by hand","cut into slices","stacked layers","round shape","small bite-sized pieces",
"dark brown color","golden brown color","bright green","red sauce","white sauce","orange color",
"pink color","glossy glaze","dusted with powder","garnished with herbs","on a wooden board",
"in a paper basket","in a cup","in a glass","in a shell","wrapped in a leaf","chopped pieces",
"drizzled sauce","crunchy","soft and fluffy","gooey","juicy","spicy","sweet dessert","savory meal",
"breakfast food","street food","seafood","fried food","baked","steamed","raw","smoked meat",
"roasted meat","stew","dumpling-like","cold dessert","creamy dessert","pie-like","sandwich-like",
"salad-like","soup-like","grain dish","fried potato","bread-based","dip or spread","spiced"]
ALLOWED = {"and","of","the","fried","grilled","french","hot","red","baby","back","club","prime","pulled","sour","cup","plate"}

def toks(s):
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"[a-z]+", s.lower())}

cls = classes()
assert set(ING) == set(cls), set(cls) ^ set(ING)
leak = set().union(*[toks(c) for c in cls]) - ALLOWED
ok = lambda s: not (toks(s) & leak)

vocab = [w for w in VOCAB if ok(w)]
print("dropped from vocab:", [w for w in VOCAB if not ok(w)])

tok = CLIPTokenizerFast.from_pretrained("openai/clip-vit-base-patch32")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()

@torch.no_grad()
def enc(texts, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        t = tok(texts[i:i + bs], padding=True, truncation=True, max_length=77, return_tensors="pt")
        f = model.get_text_features(**t)
        f = getattr(f, "pooler_output", f)
        out.append(torch.nn.functional.normalize(f, dim=-1))
    return torch.cat(out).numpy()

norm = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
V = enc([f"a photo of food, {w}" for w in vocab])
C = enc([f"a photo of {c.replace('_', ' ')}, a type of food" for c in cls])

B, bstrings = [], {}
for c in cls:
    ph = [p for p in ING[c] if ok(p)]
    if len(ph) < 3:
        print("WARNING too few phrases left for", c, ph)
    strs = [f"a dish with {', '.join(cm)}" for cm in combinations(ph, min(3, len(ph)))]
    bstrings[c] = strs
    B.append(enc(strs))
Bproto = norm(np.stack([b.mean(0) for b in B]))
np.savez(F / "text_class.npz", C=C, Bproto=Bproto)
json.dump(bstrings, open(F / "text_B_strings.json", "w"), indent=1)

rng = np.random.default_rng(42)
for sp in ["train", "val", "test"]:
    x, y = load(sp)
    top = np.argsort(-(x @ V.T), axis=1)[:, :5]
    A = norm(V[top].mean(1))
    Bi = np.stack([B[c][rng.integers(len(B[c]))] for c in y])
    np.savez(F / f"text_{sp}.npz", A=A, B=Bi, C=C[y])
    json.dump([[vocab[j] for j in r] for r in top], open(F / f"text_A_phrases_{sp}.json", "w"))
print("done")