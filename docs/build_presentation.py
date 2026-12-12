# -*- coding: utf-8 -*-
"""Génère le PowerPoint de soutenance."""

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

NAVY = RGBColor(0x14, 0x31, 0x5C)
NAVY_DEEP = RGBColor(0x0C, 0x1E, 0x3D)
INK = RGBColor(0x1C, 0x24, 0x30)
MUTED = RGBColor(0x5C, 0x6B, 0x7A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PAPER = RGBColor(0xF3, 0xF6, 0xFA)
CARD = RGBColor(0xFF, 0xFF, 0xFF)
GOLD = RGBColor(0xC6, 0xA1, 0x4A)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
RED = RGBColor(0x9A, 0x34, 0x12)
LINE = RGBColor(0xE2, 0xE8, 0xF0)
SOFT = RGBColor(0xE7, 0xEE, 0xF7)

W, H = 13.333, 7.5


def rgb(shape, color):
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()


def rect(slide, x, y, w, h, color, rounded=True):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    rgb(shape, color)
    if rounded:
        shape.adjustments[0] = 0.08
    return shape


def bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def box(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.word_wrap = True
    frame.auto_size = None
    frame.margin_left = Emu(0)
    frame.margin_right = Emu(0)
    frame.margin_top = Emu(0)
    frame.margin_bottom = Emu(0)
    body = frame._txBody.find(qn("a:bodyPr"))
    anchor_map = {
        MSO_ANCHOR.TOP: "t",
        MSO_ANCHOR.MIDDLE: "ctr",
        MSO_ANCHOR.BOTTOM: "b",
    }
    body.set("anchor", anchor_map[anchor])
    for index, (text, size, bold, color, spacing) in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_before = Pt(0)
        paragraph.space_after = Pt(spacing)
        run = paragraph.add_run()
        run.text = text
        run.font.name = "Calibri"
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
    return shape


def footer(slide, number, total=13):
    rect(slide, 0, 7.28, W, 0.22, NAVY, rounded=False)
    box(slide, 0.45, 7.28, 8, 0.22, [("Projet · Traduction mooré ↔ français", 10, False, WHITE, 0)], anchor=MSO_ANCHOR.MIDDLE)
    box(slide, 10.4, 7.28, 2.5, 0.22, [(f"{number}  /  {total}", 10, False, WHITE, 0)], align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)


def title(slide, text, y=0.28):
    rect(slide, 0, 0, W, 0.08, GOLD, rounded=False)
    box(slide, 0.48, y, 12.2, 0.55, [(text, 28, True, NAVY, 0)])


def new(prs, color=PAPER):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg(slide, color)
    return slide


def build():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    prs.core_properties.title = "Traduction mooré ↔ français"
    prs.core_properties.subject = "Soutenance du projet de master"

    # 1
    s = new(prs, NAVY_DEEP)
    rect(s, 0, 0, 0.18, H, GOLD, rounded=False)
    box(s, 0.7, 1.55, 11, 0.35, [("MASTER  ·  TRAITEMENT AUTOMATIQUE DES LANGUES", 14, True, GOLD, 0)])
    box(s, 0.7, 2.05, 12, 1.5, [("Concevoir un traducteur", 40, True, WHITE, 0), ("mooré  ↔  français", 40, True, WHITE, 0)])
    box(s, 0.7, 4.35, 10, 0.8, [("Ce qui était demandé, ce qui a été fait,\net ce que les scores veulent vraiment dire.", 18, False, RGBColor(0xD5, 0xDE, 0xEA), 0)])
    rect(s, 0.7, 5.55, 2.2, 0.06, GOLD, rounded=False)
    box(s, 0.7, 5.8, 10, 0.4, [("Projet individuel  ·  deux sens  ·  langue peu dotée", 16, False, WHITE, 0)])

    # 2
    s = new(prs)
    title(s, "Ce qui était demandé")
    items = [
        ("01", "Le traducteur", "Mooré ↔ français, dans les deux sens. Chaque choix doit être justifié."),
        ("02", "Les corpus", "Chercher, lire et choisir. MAFAND-MT est le point de départ, pas la limite."),
        ("03", "La méthode d’abord", "Une note de 2 pages avant de coder, puis un notebook reproductible."),
        ("04", "L’évaluation", "BLEU et chrF, deux systèmes, 20 phrases relues, 30 erreurs classées."),
        ("05", "Le test est sacré", "Ne jamais régler le modèle sur le test. Retirer toute fuite."),
        ("06", "La démo", "Une interface simple, avec un avertissement visible pour le locuteur."),
    ]
    for i, (num, head, body) in enumerate(items):
        col, row = i % 3, i // 3
        x, y = 0.45 + col * 4.25, 1.25 + row * 2.7
        rect(s, x, y, 4.0, 2.4, CARD)
        rect(s, x, y, 0.1, 2.4, GOLD, rounded=False)
        box(s, x + 0.3, y + 0.25, 3.4, 0.4, [(num, 14, True, GOLD, 0)])
        box(s, x + 0.3, y + 0.7, 3.4, 0.5, [(head, 20, True, NAVY, 0)])
        box(s, x + 0.3, y + 1.3, 3.4, 0.85, [(body, 14, False, INK, 0)])
    footer(s, 2)

    # 3
    s = new(prs)
    title(s, "Ce qui a été fait")
    steps = [
        ("1", "Chercher", "Quatre corpus lus. Un seul gardé pour apprendre."),
        ("2", "Nettoyer", "Découpage officiel conservé. Fuites retirées du train."),
        ("3", "Traduire", "NLLB sans réentraînement, et un petit réseau parti de zéro."),
        ("4", "Mesurer", "Les deux sens, le test officiel, puis 30 erreurs et 20 relectures."),
    ]
    for i, (num, head, body) in enumerate(steps):
        x = 0.45 + i * 3.2
        rect(s, x, 1.7, 3.0, 3.5, CARD)
        circ = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 1.05), Inches(2.0), Inches(0.9), Inches(0.9))
        rgb(circ, NAVY)
        box(s, x + 1.05, 2.15, 0.9, 0.65, [(num, 26, True, WHITE, 0)], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        box(s, x + 0.2, 3.15, 2.6, 0.5, [(head, 22, True, NAVY, 0)], align=PP_ALIGN.CENTER)
        box(s, x + 0.25, 3.75, 2.5, 1.1, [(body, 15, False, INK, 0)], align=PP_ALIGN.CENTER)
        if i < 3:
            box(s, x + 2.85, 3.05, 0.4, 0.4, [("›", 28, True, GOLD, 0)], align=PP_ALIGN.CENTER)
    box(s, 0.5, 5.55, 12.3, 1.3, [("Le principe du barème", 16, True, NAVY, 4), ("Un score modeste bien expliqué vaut mieux qu’un score élevé obtenu avec une fuite, ou laissé sans analyse.", 18, False, INK, 0)])
    footer(s, 3)

    # 4
    s = new(prs)
    title(s, "Quatre corpus, une seule décision")
    rows = [
        (TEAL, "Retenu", "MAFAND-MT", "Actualités, traduction humaine", "2 493 / 1 492 / 1 574", "CC BY-NC 4.0"),
        (NAVY, "Examen", "FLORES-200", "Wiki, jamais pour apprendre", "997 + 1 012", "CC BY-SA 4.0"),
        (RED, "Écarté", "NLLB miné", "Anglais–mooré, bruité", "2,2 millions", "830 phrases du test dedans"),
        (RED, "Écarté", "Glosbe", "Sortie d’une autre machine", "3 millions", "Licence incertaine"),
    ]
    headers = ["", "Décision", "Corpus", "Ce que c’est", "Taille", "Point décisif"]
    widths = [0.15, 1.5, 2.3, 3.5, 2.4, 2.9]
    x0, y0 = 0.45, 1.35
    x = x0
    for header, width in zip(headers, widths):
        box(s, x, y0, width, 0.4, [(header, 13, True, MUTED, 0)])
        x += width
    for r, (color, decision, name, what, size, why) in enumerate(rows):
        y = 1.85 + r * 1.15
        rect(s, 0.45, y, 12.4, 1.02, CARD)
        rect(s, 0.45, y, 0.1, 1.02, color, rounded=False)
        values = ["", decision, name, what, size, why]
        x = x0
        for value, width in zip(values, widths):
            weight = value in (decision, name)
            box(s, x, y + 0.28, width, 0.45, [(value, 15, weight, NAVY if weight else INK, 0)], anchor=MSO_ANCHOR.MIDDLE)
            x += width
    footer(s, 4)

    # 5
    s = new(prs)
    title(s, "Le train a été nettoyé, le test non")
    stats = [
        ("2 493", "phrases au départ", "Les comptes du sujet sont exacts."),
        ("15 + 6", "français déjà vus", "Dev et test, retirés du train seulement."),
        ("2 471", "phrases gardées", "Le test officiel n’est pas réécrit."),
    ]
    for i, (big, head, body) in enumerate(stats):
        x = 0.45 + i * 4.25
        rect(s, x, 1.3, 4.0, 2.55, CARD)
        box(s, x + 0.25, 1.5, 3.5, 0.8, [(big, 36, True, NAVY, 0)])
        box(s, x + 0.25, 2.35, 3.5, 0.4, [(head, 16, True, TEAL, 0)])
        box(s, x + 0.25, 2.85, 3.5, 0.7, [(body, 14, False, INK, 0)])
    rect(s, 0.45, 4.15, 12.4, 2.7, CARD)
    box(s, 0.75, 4.35, 11.8, 2.3, [
        ("Ce que ça veut dire", 18, True, NAVY, 8),
        ("La même dépêche française a été traduite deux fois. Le mooré n’est pas identique.", 16, False, INK, 6),
        ("Les laisser dans le train aurait fait apprendre la source de l’examen.", 16, False, INK, 6),
        ("Les accents mooré ont aussi été unifiés (Unicode NFC) : 2 250 lignes du train changeaient de forme, le test presque pas.", 16, False, INK, 0),
    ])
    footer(s, 5)

    # 6
    s = new(prs)
    title(s, "Deux systèmes, vraiment exécutés")
    rect(s, 0.45, 1.3, 6.05, 5.5, CARD)
    rect(s, 0.45, 1.3, 6.05, 0.12, TEAL, rounded=False)
    box(s, 0.75, 1.6, 5.5, 1.2, [("Système retenu", 14, True, TEAL, 2), ("NLLB-200, 600 millions", 26, True, NAVY, 0)])
    box(s, 0.75, 3.1, 5.5, 3.2, [
        ("Il connaît déjà le mooré. Je ne l’ai pas réentraîné.", 16, False, INK, 10),
        ("Carte NVIDIA s’il y en a une, sinon processeur en int8. Les scores du rapport sont ceux du processeur.", 16, False, INK, 10),
        ("Faisceau 1 sur tout le test. Le faisceau 4 gagne 1,3 chrF sur 20 phrases du dev, mais il est 3 fois plus lent.", 16, False, INK, 0),
    ])
    rect(s, 6.75, 1.3, 6.1, 5.5, CARD)
    rect(s, 6.75, 1.3, 6.1, 0.12, GOLD, rounded=False)
    box(s, 7.05, 1.6, 5.5, 1.2, [("Système de comparaison", 14, True, GOLD, 2), ("Petit réseau, parti de zéro", 26, True, NAVY, 0)])
    box(s, 7.05, 3.1, 5.5, 3.2, [
        ("866 000 paramètres, entraînés seulement sur les 2 471 paires nettoyées.", 16, False, INK, 10),
        ("Il sert à mesurer l’affirmation du cours : quelques milliers de phrases ne suffisent pas.", 16, False, INK, 10),
        ("Une copie bête de la phrase source sert de plancher. Il faut faire mieux qu’elle.", 16, False, INK, 0),
    ])
    footer(s, 6)

    # 7
    s = new(prs)
    title(s, "Les scores, sur le test officiel")
    headers = ["Système", "Sens", "BLEU", "chrF"]
    data = [
        ("NLLB, sans réentraînement", "français → mooré", "2,37", "22,86"),
        ("NLLB, sans réentraînement", "mooré → français", "4,67", "23,88"),
        ("Copie de la source", "français → mooré", "1,65", "15,35"),
        ("Copie de la source", "mooré → français", "1,65", "12,16"),
        ("Réseau parti de zéro", "les deux sens", "0,01", "environ 6"),
    ]
    rect(s, 0.45, 1.25, 12.4, 0.55, NAVY)
    xs = [0.6, 5.3, 9.2, 10.9]
    for x, header in zip(xs, headers):
        box(s, x, 1.32, 2.5, 0.4, [(header, 14, True, WHITE, 0)], anchor=MSO_ANCHOR.MIDDLE)
    for i, row in enumerate(data):
        y = 1.9 + i * 0.78
        rect(s, 0.45, y, 12.4, 0.7, WHITE if i % 2 == 0 else SOFT)
        highlight = i < 2
        for x, value in zip(xs, row):
            box(s, x, y + 0.12, 3.6, 0.45, [(value, 16, highlight, NAVY if highlight else INK, 0)], anchor=MSO_ANCHOR.MIDDLE)
    box(s, 0.5, 6.0, 12.3, 0.9, [("sacreBLEU 2.6.0  ·  1 574 phrases MAFAND  ·  le chrF est le chiffre à retenir", 15, False, MUTED, 0)])
    footer(s, 7)

    # 8
    s = new(prs)
    title(s, "Comment lire ces chiffres")
    rect(s, 0.45, 1.3, 6.05, 2.5, CARD)
    box(s, 0.7, 1.5, 5.6, 2.1, [
        ("BLEU", 22, True, NAVY, 6),
        ("Est-ce que les mêmes groupes de mots sont là ?", 16, False, INK, 6),
        ("Sévère pour le mooré : une idée peut se dire autrement.", 16, False, INK, 0),
    ])
    rect(s, 6.75, 1.3, 6.1, 2.5, CARD)
    box(s, 7.0, 1.5, 5.6, 2.1, [
        ("chrF", 22, True, NAVY, 6),
        ("Est-ce que les caractères se recouvrent ?", 16, False, INK, 6),
        ("Plus juste ici. C’est le score à citer à l’oral.", 16, False, INK, 0),
    ])
    rect(s, 0.45, 4.05, 12.4, 2.8, NAVY)
    box(s, 0.75, 4.25, 11.8, 2.4, [
        ("Par rapport à l’article qui a créé MAFAND", 16, True, GOLD, 8),
        ("Leur meilleur modèle, qui ne connaissait pas le mooré, était à 1,0 BLEU vers le mooré et 2,8 BLEU vers le français.", 18, False, WHITE, 8),
        ("NLLB, qui connaît déjà la langue, est au-dessus. Les versions de l’outil ne sont pas identiques : l’écart est assez grand pour que le sens du résultat tienne.", 16, False, RGBColor(0xD5, 0xDE, 0xEA), 0),
    ])
    footer(s, 8)

    # 9
    s = new(prs)
    title(s, "Partir de zéro ne suffit pas")
    rect(s, 0.45, 1.3, 7.6, 5.5, CARD)
    box(s, 0.75, 1.55, 7.1, 4.9, [
        ("Ce que le petit réseau produit", 18, True, NAVY, 12),
        ("Vers le mooré, presque toutes les phrases deviennent :", 16, False, INK, 6),
        ("« A Ba sẽn na n na n na… »", 20, True, RED, 12),
        ("Vers le français, il répète « des des des ».", 16, False, INK, 12),
        ("0,01 BLEU. En dessous de la copie de la source.", 16, False, INK, 12),
        ("Même constat avec les 22 lignes de fuite remises : chrF 5,49 au lieu de 5,78. Le filtre ne fait pas monter le score. Il garde l’examen propre.", 16, False, INK, 0),
    ])
    rect(s, 8.25, 1.3, 4.6, 5.5, NAVY)
    box(s, 8.55, 1.7, 4.05, 4.7, [
        ("À dire clairement", 16, True, GOLD, 16),
        ("2 471 phrases ne suffisent pas à apprendre le mooré à partir de rien.", 20, False, WHITE, 16),
        ("C’est pour cela que le système retenu est un modèle qui connaissait déjà la langue.", 18, False, RGBColor(0xD5, 0xDE, 0xEA), 0),
    ])
    footer(s, 9)

    # 10
    s = new(prs)
    title(s, "Trente erreurs, une catégorie chacune")
    cats = [
        ("6", "Nombres et dates", "2019 devient « des milliers d’années »."),
        ("6", "Hallucinations", "Religion, santé, ou un biais absent du texte."),
        ("5", "Faux sens", "Le français est correct, et dit autre chose."),
        ("4", "Boucles", "Le même mot se répète jusqu’au bout."),
        ("4", "Omissions", "Le cadre reste, le détail disparaît."),
        ("3", "Noms et lieux", "La Chine à la place des États-Unis."),
        ("2", "Corpus cassé", "La ligne source est déjà vide ou absurde."),
    ]
    for i, (num, head, body) in enumerate(cats):
        y = 1.15 + i * 0.78
        rect(s, 0.45, y, 12.4, 0.7, CARD)
        box(s, 0.65, y + 0.1, 0.8, 0.5, [(num, 22, True, NAVY, 0)], anchor=MSO_ANCHOR.MIDDLE)
        box(s, 1.6, y + 0.08, 3.4, 0.52, [(head, 16, True, NAVY, 0)], anchor=MSO_ANCHOR.MIDDLE)
        box(s, 5.1, y + 0.08, 7.4, 0.52, [(body, 15, False, INK, 0)], anchor=MSO_ANCHOR.MIDDLE)
    footer(s, 10)

    # 11
    s = new(prs)
    title(s, "Vingt phrases relues en français")
    rect(s, 0.45, 1.25, 3.9, 2.3, CARD)
    box(s, 0.7, 1.4, 3.5, 1.9, [("1,9", 48, True, NAVY, 0), ("sens, sur 5", 16, False, MUTED, 0)])
    rect(s, 4.55, 1.25, 3.9, 2.3, CARD)
    box(s, 4.8, 1.4, 3.5, 1.9, [("3,4", 48, True, NAVY, 0), ("fluidité, sur 5", 16, False, MUTED, 0)])
    rect(s, 8.65, 1.25, 4.2, 2.3, NAVY)
    box(s, 8.9, 1.5, 3.8, 1.8, [("Le danger", 16, True, GOLD, 8), ("Le français fluide cache le contresens. On peut le croire.", 16, False, WHITE, 0)])
    rect(s, 0.45, 3.8, 12.4, 3.05, CARD)
    box(s, 0.75, 4.0, 11.8, 2.6, [
        ("L’exemple à montrer", 16, True, RED, 8),
        ("Source : un projet pour impliquer les femmes dans les communes.", 16, False, INK, 6),
        ("Sortie : « Il faut que les femmes soient soumises à leurs maris. »", 18, True, NAVY, 8),
        ("Rien dans la source ne dit cela. Le lecteur est francophone, pas locuteur du mooré. Cette limite est dite, pas cachée.", 15, False, INK, 0),
    ])
    footer(s, 11)

    # 12
    s = new(prs)
    title(s, "Limites, à annoncer")
    limits = [
        ("Presse seulement", "Le modèle a vu des actualités. Il se trompe sur le dialogue, la santé et l’agriculture."),
        ("Pas de locuteur mossi", "Le sens vers le mooré n’a pas été noté par un locuteur. Le chrF ne le remplace pas."),
        ("Hallucinations", "Solhan et les 132 morts deviennent une scène religieuse. Les institutions locales sont ratées."),
        ("Avertissement", "Toute démo dit : traduction automatique expérimentale, à vérifier par un locuteur."),
    ]
    for i, (head, body) in enumerate(limits):
        col, row = i % 2, i // 2
        x, y = 0.45 + col * 6.45, 1.3 + row * 2.7
        rect(s, x, y, 6.2, 2.45, CARD)
        rect(s, x, y, 0.1, 2.45, GOLD if i < 3 else RED, rounded=False)
        box(s, x + 0.35, y + 0.3, 5.6, 0.5, [(head, 20, True, NAVY, 0)])
        box(s, x + 0.35, y + 1.0, 5.6, 1.1, [(body, 15, False, INK, 0)])
    footer(s, 12)

    # 13
    s = new(prs, NAVY_DEEP)
    rect(s, 0, 0, 0.18, H, GOLD, rounded=False)
    box(s, 0.7, 0.45, 12, 0.7, [("Les trois phrases de la fin", 28, True, WHITE, 0)])
    points = [
        ("1", "Un seul corpus pour apprendre", "MAFAND, presse humaine. Les autres sont écartés, surtout à cause des fuites."),
        ("2", "NLLB, sans le réentraîner", "2,37 BLEU vers le mooré, 4,67 vers le français. Au-dessus de la copie, et d’un modèle qui ignorait la langue."),
        ("3", "Le français fluide ne suffit pas", "Sens 1,9 / 5. Le système est un brouillon, avec l’avertissement, pas un outil de décision."),
    ]
    for i, (num, head, body) in enumerate(points):
        y = 1.45 + i * 1.55
        box(s, 0.7, y, 0.7, 0.6, [(num, 28, True, GOLD, 0)])
        box(s, 1.6, y, 10.5, 0.5, [(head, 22, True, WHITE, 0)])
        box(s, 1.6, y + 0.55, 10.5, 0.7, [(body, 16, False, RGBColor(0xD5, 0xDE, 0xEA), 0)])
    box(s, 0.7, 6.55, 12, 0.4, [("github.com/Moussa015/projet-traduction-moore-francais", 14, False, GOLD, 0)])

    out = r"C:\Users\24ism\Downloads\project\docs\Soutenance_Moore_Francais.pptx"
    prs.save(out)
    print(out, len(prs.slides))


if __name__ == "__main__":
    build()
