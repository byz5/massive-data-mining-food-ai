import json, re
from itertools import combinations
import numpy as np, torch
from transformers import CLIPModel, CLIPTokenizerFast
from common import *

# B: coarse, generic descriptions shared by ~10 foods per group (vague on purpose)
GROUPS = {
"sweet": ("apple_pie baklava beignets bread_pudding cannoli carrot_cake cheesecake chocolate_cake chocolate_mousse churros creme_brulee cup_cakes donuts frozen_yogurt ice_cream macarons panna_cotta red_velvet_cake strawberry_shortcake tiramisu",
          ["sweet dessert","sugary","rich and indulgent","served as a treat","baked or chilled"]),
"breakfast": ("breakfast_burrito eggs_benedict french_toast huevos_rancheros omelette pancakes waffles",
          ["morning meal","served warm","soft and golden","often with syrup","brunch plate"]),
"soup": ("clam_chowder french_onion_soup hot_and_sour_soup lobster_bisque miso_soup pho ramen",
          ["served in a bowl","warm liquid","savory broth","hot and comforting","eaten with a spoon"]),
"salad": ("beet_salad caesar_salad caprese_salad greek_salad seaweed_salad",
          ["fresh and light","cold dish","mixed ingredients","tossed with dressing","healthy side"]),
"raw": ("beef_carpaccio beef_tartare ceviche oysters sashimi sushi tuna_tartare",
          ["served chilled","raw or lightly cured","thin cuts","delicate","appetizer"]),
"seafood": ("crab_cakes escargots fish_and_chips fried_calamari grilled_salmon lobster_roll_sandwich mussels paella scallops shrimp_and_grits",
          ["from the sea","savory","seafood dish","tender","served with lemon"]),
"meat": ("baby_back_ribs chicken_curry chicken_wings filet_mignon foie_gras peking_duck pork_chop prime_rib steak",
          ["savory main course","cooked meat","rich and hearty","seared or roasted","served with sides"]),
"handheld": ("chicken_quesadilla club_sandwich croque_madame grilled_cheese_sandwich hamburger hot_dog nachos pizza pulled_pork_sandwich tacos",
          ["eaten by hand","savory","stacked or folded","casual meal","tortilla or bun"]),
"carb": ("bibimbap fried_rice gnocchi lasagna macaroni_and_cheese pad_thai ravioli risotto spaghetti_bolognese spaghetti_carbonara",
          ["savory","comforting","served on a plate","starchy base","sauce coating"]),
"snack": ("bruschetta cheese_plate deviled_eggs dumplings edamame falafel french_fries garlic_bread guacamole gyoza hummus onion_rings poutine samosa spring_rolls takoyaki",
          ["finger food","crispy","savory bites","appetizer","shared plate"]),
}
ING = {c: ph for names, ph in GROUPS.values() for c in names.split()}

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