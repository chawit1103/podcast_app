"""Audio tags, named the way ElevenLabs Eleven v4 names them.

One list drives three things: how the script splitter reads a tag
(thai_text.classify_tag), the tag buttons above the script, and the
"Audio Tags" guide tab (with its sample clips).

Where OmniVoice can do the same thing as Eleven v4, the tag has the v4 name
([laughs], [sighs], [pause], [long pause], [excited], [whispers] ...).
The older Thai tags ([หัวเราะ] [ช้า] [หยุด 2] [ลาก ...]) still work as aliases,
so old scripts read exactly as before.

How each kind works here (OmniVoice is not Eleven v4):
  emotion  -> switches the voice's reference clip ("mood clip" in the voice
              library) until the end of the paragraph or the next emotion tag.
              The clip may be named in English or Thai: [happy] uses a clip
              called "happy" or "ดีใจ", whichever the voice has.
  reaction -> a non-verbal sound OmniVoice makes inside the sentence.
  pacing   -> speed for the rest of the paragraph, or a silence.
  voice    -> read with another voice from the library.
  drawn    -> hold a sound word for N seconds (see stretch.py).
"""

from __future__ import annotations

from typing import Dict, List

GROUPS = [
    {"id": "emotion", "title": "อารมณ์ (Emotion)",
     "intro": "เปลี่ยนน้ำเสียงทั้งช่วง ตั้งแต่จุดที่ใส่แท็กไปจนจบย่อหน้า หรือจนเจอแท็กอารมณ์ตัวใหม่ / [normal] "
              "แท็กกลุ่มนี้ทำงานโดยสลับไปใช้ “คลิปอารมณ์” ของเสียงนั้นในคลังเสียง ถ้าเสียงยังไม่มีคลิปอารมณ์นั้น "
              "ระบบจะใช้คลิปหลักแทนและขึ้นเตือนที่ประโยค"},
    {"id": "reaction", "title": "เสียงปฏิกิริยา (Reactions)",
     "intro": "เสียงที่ไม่ใช่คำพูด เช่น หัวเราะ ถอนหายใจ อุทาน วางไว้ตรงตำแหน่งที่ต้องการในประโยคได้เลย "
              "มีผลเฉพาะจุดนั้น ไม่เปลี่ยนน้ำเสียงทั้งย่อหน้า"},
    {"id": "pacing", "title": "จังหวะและความเร็ว (Pacing)",
     "intro": "แท็กความเร็วมีผลจนจบย่อหน้า ส่วนแท็กหยุดใส่ความเงียบตรงจุดนั้นจุดเดียว"},
    {"id": "voice", "title": "เสียงตัวละคร (Voices)",
     "intro": "ให้คนอื่นในคลังเสียงพูดแทน จนจบย่อหน้า ใช้ทำบทสนทนาหลายตัวละคร (Eleven v4 ทำแบบนี้ด้วยการเลือกเสียงต่อบรรทัด)"},
    {"id": "drawn", "title": "เสียงลาก (Drawn out)",
     "intro": "ลากคำเลียนเสียงให้ยาวตามวินาทีที่กำหนด เช่น บรื้นนน เอี๊ยดดด ซึ่งโมเดลอ่านเองไม่ได้"},
]

# v4: "same"   = same tag and same meaning as Eleven v4
#     "close"  = Eleven v4 has the idea; here it works as described
#     "app"    = only in this app (Eleven v4 has no such tag)
TAGS: List[dict] = [
    # ---------------------------------------------------------------- emotion
    {"key": "happy", "tag": "[happy]", "group": "emotion", "kind": "mood", "v4": "close", "th": "ดีใจ ร่าเริง",
     "clips": ["happy", "ดีใจ"], "aliases": ["joyful", "cheerful", "delighted", "glad", "ดีใจ"],
     "desc": "น้ำเสียงสดใส มีความสุข เหมาะกับข่าวดี ตอนจบแบบแฮปปี้",
     "sample": "[happy] รู้ไหมครับ สุดท้ายเรื่องนี้จบลงด้วยดี ทุกคนได้กลับบ้านพร้อมหน้ากันหมดเลย"},
    {"key": "excited", "tag": "[excited]", "group": "emotion", "kind": "mood", "v4": "same", "th": "ตื่นเต้น",
     "clips": ["excited", "ตื่นเต้น", "ดีใจ"], "aliases": ["thrilled", "ตื่นเต้น"],
     "desc": "พลังสูง ตื่นเต้น เร้าใจ ถ้าเสียงไม่มีคลิป “ตื่นเต้น” จะใช้คลิป “ดีใจ” แทน",
     "sample": "[excited] แล้วจู่ๆ ประตูวังก็เปิดออก ทุกคนวิ่งกรูเข้าไปดูพร้อมกันเลยครับ"},
    {"key": "sad", "tag": "[sad]", "group": "emotion", "kind": "mood", "v4": "close", "th": "เศร้า",
     "clips": ["sad", "เศร้า"], "aliases": ["despair", "let down", "sorrowful", "crying", "เศร้า"],
     "desc": "เสียงหม่น เศร้า ผิดหวัง (v4 ใช้ [despair] / [let down] ซึ่งที่นี่ใช้ได้เหมือนกัน)",
     "sample": "[sad] คืนนั้นเธอนั่งรออยู่หน้าประตูจนรุ่งเช้า แต่เขาก็ไม่เคยกลับมาอีกเลย"},
    {"key": "angry", "tag": "[angry]", "group": "emotion", "kind": "mood", "v4": "close", "th": "โกรธ",
     "clips": ["angry", "โกรธ"], "aliases": ["mad", "aggressive", "furious", "โกรธ"],
     "desc": "โกรธ ดุดัน เสียงแข็ง (v4 ใช้ [mad] / [aggressive] ก็ได้ผลเหมือนกัน)",
     "sample": "[angry] ใครเป็นคนสั่งให้ปิดเรื่องนี้ ข้าต้องการคำตอบเดี๋ยวนี้"},
    {"key": "annoyed", "tag": "[annoyed]", "group": "emotion", "kind": "mood", "v4": "close", "th": "หงุดหงิด",
     "clips": ["annoyed", "หงุดหงิด"], "aliases": ["frustrated", "irritated", "bitter", "critical", "หงุดหงิด"],
     "desc": "รำคาญ หงุดหงิด ไม่พอใจแบบไม่ถึงกับโกรธ",
     "sample": "[annoyed] บอกกี่ครั้งแล้วว่าอย่าเอาของมาวางตรงนี้ ไม่เคยฟังกันเลยนะ"},
    {"key": "calm", "tag": "[calm]", "group": "emotion", "kind": "mood", "v4": "close", "th": "ผ่อนคลาย สงบ",
     "clips": ["calm", "ผ่อนคลาย"], "aliases": ["peaceful", "relaxed", "content", "ผ่อนคลาย"],
     "desc": "สงบ ผ่อนคลาย เหมาะกับเล่าก่อนนอน สารคดีธรรมชาติ (v4: [peaceful] / [content])",
     "sample": "[calm] ลมเย็นพัดผ่านทุ่งนา เสียงระฆังวัดดังมาแต่ไกล ทุกอย่างเงียบสงบ"},
    {"key": "serious", "tag": "[serious]", "group": "emotion", "kind": "mood", "v4": "close", "th": "จริงจัง",
     "clips": ["serious", "จริงจัง"], "aliases": ["stern", "จริงจัง"],
     "desc": "จริงจัง หนักแน่น เหมาะกับข้อเท็จจริง ข่าว ประวัติศาสตร์",
     "sample": "[serious] หลักฐานชิ้นนี้ คือสิ่งที่เปลี่ยนประวัติศาสตร์ของสยามไปตลอดกาล"},
    {"key": "warm", "tag": "[warm]", "group": "emotion", "kind": "mood", "v4": "close", "th": "อบอุ่น",
     "clips": ["warm", "อบอุ่น"], "aliases": ["gentle", "trusting", "อบอุ่น"],
     "desc": "อบอุ่น เป็นกันเอง เหมาะกับเปิด-ปิดรายการ คุยกับผู้ฟัง",
     "sample": "[warm] สวัสดีครับทุกคน ขอบคุณที่แวะมาฟังกันอีกแล้วนะครับ"},
    {"key": "playful", "tag": "[playful]", "group": "emotion", "kind": "mood", "v4": "same", "th": "สนุก ขี้เล่น",
     "clips": ["playful", "สนุก"], "aliases": ["fun", "amused", "สนุก"],
     "desc": "ขี้เล่น แซว สนุกสนาน เหมาะกับซุบซิบ เล่าเรื่องฮา",
     "sample": "[playful] เอาล่ะครับ เรื่องที่จะเล่าวันนี้ บอกเลยว่าแซ่บกว่าตอนที่แล้วอีก"},
    {"key": "mysterious", "tag": "[mysterious]", "group": "emotion", "kind": "mood", "v4": "close", "th": "ลึกลับ",
     "clips": ["mysterious", "ลึกลับ"], "aliases": ["suspenseful", "ominous", "ลึกลับ"],
     "desc": "ลึกลับ ชวนขนลุก เหมาะกับเรื่องผี เรื่องปริศนา",
     "sample": "[mysterious] ไม่มีใครรู้เลยว่า ห้องที่ถูกปิดตายห้องนั้น มีอะไรซ่อนอยู่ข้างใน"},
    {"key": "scared", "tag": "[scared]", "group": "emotion", "kind": "mood", "v4": "same", "th": "กลัว กังวล",
     "clips": ["scared", "กลัว"], "aliases": ["anxious", "nervous", "fearful", "กลัว"],
     "desc": "หวาดกลัว ประหม่า กังวล (v4: [scared] / [anxious])",
     "sample": "[scared] เดี๋ยวก่อน เมื่อกี้ได้ยินเสียงอะไรไหม มีใครอยู่ตรงนั้นหรือเปล่า"},
    {"key": "tired", "tag": "[tired]", "group": "emotion", "kind": "mood", "v4": "same", "th": "เหนื่อย อ่อนแรง",
     "clips": ["tired", "เหนื่อย"], "aliases": ["exhausted", "เหนื่อย"],
     "desc": "เหนื่อยล้า หมดแรง เหมาะกับตัวละครแก่ ป่วย หรือหลังเหตุการณ์หนัก",
     "sample": "[tired] หลานเอ๊ย ยายเดินมาทั้งวัน ขอนั่งพักสักหน่อยเถอะ"},
    {"key": "whispers", "tag": "[whispers]", "group": "emotion", "kind": "mood", "v4": "same", "th": "กระซิบ",
     "clips": ["whispers", "กระซิบ"], "aliases": ["whispering", "whisper", "hushed", "quietly", "softly", "กระซิบ"],
     "desc": "กระซิบ เสียงเบา ต้องมีคลิปอารมณ์ “กระซิบ” (อัดเสียงกระซิบไว้) จึงจะได้ผลจริง",
     "sample": "[whispers] อย่าบอกใครนะ ความลับนี้รู้กันแค่เราสองคน"},
    {"key": "shouts", "tag": "[shouts]", "group": "emotion", "kind": "mood", "v4": "same", "th": "ตะโกน",
     "clips": ["shouts", "ตะโกน"], "aliases": ["shouting", "yelling", "ตะโกน"],
     "desc": "ตะโกน เสียงดัง ต้องมีคลิปอารมณ์ “ตะโกน” จึงจะได้ผลจริง",
     "sample": "[shouts] ทุกคนหนีเร็ว ไฟไหม้แล้ว"},
    # ---------------------------------------------------------------- reaction
    {"key": "laughs", "tag": "[laughs]", "group": "reaction", "kind": "sound", "value": "laughter", "v4": "same",
     "th": "หัวเราะ", "aliases": ["laugh", "laughing", "chuckles", "giggles", "หัวเราะ"],
     "desc": "หัวเราะสั้นๆ ตรงจุดที่วางแท็ก",
     "sample": "เขาบอกว่าจะลดน้ำหนักให้ได้สิบกิโล [laughs] แต่เย็นนั้นก็สั่งหมูกระทะมากินอีกแล้ว"},
    {"key": "sighs", "tag": "[sighs]", "group": "reaction", "kind": "sound", "value": "sigh", "v4": "same",
     "th": "ถอนหายใจ", "aliases": ["sigh", "exhales", "ถอนหายใจ"],
     "desc": "ถอนหายใจ “เฮ้อ…” ลากเสียงลงด้วยเสียงผู้เล่า (โมเดลไม่ทำเสียงถอนหายใจจากแท็กเอง) · อยากได้เสียงลมหายใจจริง: อัปโหลดคลิปชื่อ sighs ในเสียงประกอบ แอปจะใช้คลิปนั้นแทน",
     "sample": "[sighs] สุดท้ายก็ต้องยอมรับความจริงว่า เราช่วยอะไรเขาไม่ได้แล้ว"},
    {"key": "gasps", "tag": "[gasps]", "group": "reaction", "kind": "sound", "value": "surprise-ah", "v4": "same",
     "th": "อ๊ะ (สะดุ้ง)", "aliases": ["gasp", "อ๊ะ"],
     "desc": "เสียงอุทานสั้นๆ แบบสะดุ้ง “อ๊ะ”",
     "sample": "เธอเปิดกล่องออกดู [gasps] ข้างในเป็นจดหมายของแม่ที่หายไปเมื่อสิบปีก่อน"},
    {"key": "startled", "tag": "[startled]", "group": "reaction", "kind": "sound", "value": "surprise-oh", "v4": "close",
     "th": "โอ้ / ตกใจ", "aliases": ["oh", "surprised", "ตกใจ", "โอ้"],
     "desc": "อุทานตกใจแบบ “โอ้” (ใน v4 [startled] เป็นอารมณ์ ที่นี่เป็นเสียงอุทาน)",
     "sample": "[startled] นี่มันเรื่องจริงเหรอ ไม่น่าเชื่อเลยว่าเขาจะทำแบบนั้น"},
    {"key": "wow", "tag": "[wow]", "group": "reaction", "kind": "sound", "value": "surprise-wa", "v4": "close",
     "th": "ว้าว", "aliases": ["amazed", "ว้าว"],
     "desc": "ทึ่ง ประทับใจ “ว้าว” (v4 ใช้ [amazed] ก็ได้ผลเหมือนกัน)",
     "sample": "[wow] ทองคำทั้งห้อง เยอะขนาดนี้ใครจะไปคิดว่ามีอยู่จริง"},
    {"key": "hmm", "tag": "[hmm]", "group": "reaction", "kind": "sound", "value": "confirmation-en", "v4": "close",
     "th": "อืม / อ๋อ", "aliases": ["mm-hmm", "agrees", "aha", "อืม", "อ๋อ"],
     "desc": "อืม รับรู้ เห็นด้วย หรือ อ๋อ เข้าใจแล้ว",
     "sample": "[hmm] ก็มีเหตุผลนะครับ ถ้ามองจากมุมของคนในยุคนั้น"},
    {"key": "hmm-q", "tag": "[hmm?]", "group": "reaction", "kind": "sound", "value": "question-en", "v4": "app",
     "th": "หืม (ถาม)", "aliases": ["questioning", "หืม"],
     "desc": "หืม เสียงขึ้นแบบตั้งคำถาม",
     "sample": "[hmm?] แล้วเงินก้อนนั้นหายไปไหนล่ะครับ"},
    {"key": "huh", "tag": "[huh]", "group": "reaction", "kind": "sound", "value": "question-ei", "v4": "close",
     "th": "เอ๊ะ (สงสัย)", "aliases": ["confused", "puzzled", "เอ๊ะ", "สงสัย"],
     "desc": "เอ๊ะ สงสัย งง (ใน v4 [confused] เป็นอารมณ์ ที่นี่เป็นเสียงอุทาน)",
     "sample": "[huh] เดี๋ยวนะ ถ้าเขาอยู่ที่เชียงใหม่ แล้วใครเป็นคนเขียนจดหมายฉบับนี้"},
    {"key": "huffs", "tag": "[huffs]", "group": "reaction", "kind": "sound", "value": "dissatisfaction-hnn", "v4": "close",
     "th": "ฮึ่ม (ไม่พอใจ)", "aliases": ["scoffs", "grumbles", "displeased", "ฮึ่ม", "ไม่พอใจ"],
     "desc": "ฮึ่ม เสียงขึ้นจมูกแบบไม่พอใจ",
     "sample": "[huffs] จะมาขอโทษตอนนี้ มันสายไปแล้ว"},
    # ---------------------------------------------------------------- pacing
    {"key": "slowly", "tag": "[slowly]", "group": "pacing", "kind": "speed", "value": 0.88, "v4": "same",
     "th": "ช้า", "aliases": ["slow", "ช้า"],
     "desc": "พูดช้าลง (×0.88) จนจบย่อหน้า ใช้เน้นประโยคสำคัญ",
     "sample": "[slowly] และนี่ คือความลับที่ถูกเก็บไว้นานกว่าร้อยปี"},
    {"key": "very-slowly", "tag": "[very slowly]", "group": "pacing", "kind": "speed", "value": 0.78, "v4": "app",
     "th": "ช้ามาก", "aliases": ["ช้ามาก"],
     "desc": "ช้ามาก (×0.78) ใช้ช่วงสั้นๆ ที่ต้องการให้คนฟังค่อยๆ ซึมซับ",
     "sample": "[very slowly] และนี่ คือความลับที่ถูกเก็บไว้นานกว่าร้อยปี"},
    {"key": "rushed", "tag": "[rushed]", "group": "pacing", "kind": "speed", "value": 1.12, "v4": "same",
     "th": "เร็ว", "aliases": ["fast", "quickly", "speedy", "snappy", "เร็ว"],
     "desc": "พูดเร็วขึ้น (×1.12) จนจบย่อหน้า เหมาะกับฉากเร่งรีบ ไล่ล่า",
     "sample": "[rushed] เขาคว้ากระเป๋า วิ่งลงบันได กระโดดขึ้นรถ แล้วขับออกไปทันที"},
    {"key": "very-fast", "tag": "[very fast]", "group": "pacing", "kind": "speed", "value": 1.25, "v4": "app",
     "th": "เร็วมาก", "aliases": ["very rushed", "เร็วมาก"],
     "desc": "เร็วมาก (×1.25) ใช้ช่วงสั้นๆ เช่น พูดรัวตอนตกใจ",
     "sample": "[very fast] เขาคว้ากระเป๋า วิ่งลงบันได กระโดดขึ้นรถ แล้วขับออกไปทันที"},
    {"key": "pause", "tag": "[pause]", "group": "pacing", "kind": "pause", "value": 1.0, "v4": "same",
     "th": "หยุด 1 วินาที", "aliases": ["หยุด", "หยุด 1"],
     "desc": "เว้นเงียบ 1 วินาที ตรงจุดนั้น · กำหนดเองได้ เช่น [pause 3] = 3 วินาที (สูงสุด 10)",
     "sample": "คนที่อยู่เบื้องหลังเรื่องทั้งหมดนี้ก็คือ [pause] พี่ชายแท้ๆ ของเขาเอง"},
    {"key": "short-pause", "tag": "[short pause]", "group": "pacing", "kind": "pause", "value": 0.5, "v4": "app",
     "th": "หยุดสั้น", "aliases": ["หยุด 0.5"],
     "desc": "เว้นสั้นๆ ครึ่งวินาที ใช้เว้นหายใจระหว่างวลี",
     "sample": "เขามีทุกอย่าง [short pause] เงิน [short pause] อำนาจ [short pause] และชื่อเสียง"},
    {"key": "long-pause", "tag": "[long pause]", "group": "pacing", "kind": "pause", "value": 2.0, "v4": "same",
     "th": "หยุดนาน", "aliases": ["หยุด 2"],
     "desc": "เว้นเงียบ 2 วินาที สร้างความลุ้นก่อนเฉลย",
     "sample": "และผลการตรวจก็ออกมาว่า [long pause] ไม่ใช่ลูกของเขา"},
    {"key": "normal", "tag": "[normal]", "group": "pacing", "kind": "reset", "v4": "app",
     "th": "กลับปกติ", "aliases": ["neutral", "reset", "ปกติ"],
     "desc": "ยกเลิกอารมณ์และความเร็วที่ตั้งไว้ กลับเป็นเสียงปกติกลางย่อหน้า",
     "sample": "[excited] แล้วเขาก็ชนะการแข่งขันจนได้ [normal] แต่เรื่องยังไม่จบแค่นั้นครับ"},
    # ---------------------------------------------------------------- voice
    {"key": "voice", "tag": "[voice ชื่อเสียง]", "group": "voice", "kind": "voice", "v4": "close",
     "th": "เปลี่ยนผู้พูด", "aliases": ["เสียง ชื่อเสียง"],
     "desc": "อ่านด้วยเสียงอื่นในคลัง จนจบย่อหน้า ใช้ชื่อหน้าสุดของเสียงได้ เช่น [voice V05] · ใส่อารมณ์ต่อได้ เช่น [voice V05, sad]",
     "sample": "ยายเงยหน้าขึ้นมองแล้วพูดว่า\n\n{voice} หลานเอ๊ย ยายรอวันนี้มานานแล้ว\n\n[narrator] แล้วทั้งคู่ก็กอดกันร้องไห้"},
    {"key": "narrator", "tag": "[narrator]", "group": "voice", "kind": "voice-reset", "v4": "app",
     "th": "กลับเสียงผู้เล่า", "aliases": ["main voice", "เสียงหลัก", "เสียงผู้เล่า"],
     "desc": "กลับมาใช้เสียงหลักของตอน (ปกติขึ้นย่อหน้าใหม่ก็กลับเองอยู่แล้ว)",
     "sample": ""},
    # ---------------------------------------------------------------- drawn out
    {"key": "drawn-shaky", "tag": "[drawn out บรื้น 2 shaky]", "group": "drawn", "kind": "stretch", "v4": "close",
     "th": "ลากเสียงสั่น", "aliases": ["ลาก บรื้น 2 สั่น"],
     "desc": "ลากคำ “บรื้น” 2 วินาที เสียงสั่นแบบเครื่องยนต์",
     "sample": "รถคันนั้นวิ่งผ่านหน้าบ้านไป [drawn out บรื้น 2 shaky] แล้วทุกอย่างก็เงียบลง",
     "plain": "รถคันนั้นวิ่งผ่านหน้าบ้านไป บรื้นนนนน แล้วทุกอย่างก็เงียบลง"},
    {"key": "drawn-rising", "tag": "[drawn out เอี๊ยด 2 rising]", "group": "drawn", "kind": "stretch", "v4": "close",
     "th": "ลากเสียงขึ้น", "aliases": ["ลาก เอี๊ยด 2 ขึ้น"],
     "desc": "ลากคำ “เอี๊ยด” 2 วินาที เสียงไต่สูงแบบบานพับประตู",
     "sample": "ประตูไม้บานเก่าค่อยๆ เปิดออก [drawn out เอี๊ยด 2 rising] ไม่มีใครอยู่ข้างในเลย",
     "plain": "ประตูไม้บานเก่าค่อยๆ เปิดออก เอี๊ยดดดดด ไม่มีใครอยู่ข้างในเลย"},
    {"key": "drawn-falling", "tag": "[drawn out ฟิ้ว 2 falling]", "group": "drawn", "kind": "stretch", "v4": "close",
     "th": "ลากเสียงลง", "aliases": ["ลาก ฟิ้ว 2 ลง"],
     "desc": "ลากคำ “ฟิ้ว” 2 วินาที เสียงต่ำลงแบบลมพัดหรือของพุ่งผ่าน",
     "sample": "ลูกธนูพุ่งผ่านหัวไป [drawn out ฟิ้ว 2 falling] ปักเข้ากับเสาข้างหลังพอดี",
     "plain": "ลูกธนูพุ่งผ่านหัวไป ฟิ้วววววว ปักเข้ากับเสาข้างหลังพอดี"},
    {"key": "drawn-bare", "tag": "[drawn out] คำ", "group": "drawn", "kind": "stretch", "v4": "same",
     "th": "ลากคำถัดไป", "aliases": [],
     "desc": "แบบ v4: วางแท็กหน้าคำ แล้วคำที่ตามมาจะถูกลาก 1.8 วินาที · ใส่เวลาและสไตล์ได้ เช่น [drawn out 3 shaky] บรื้น",
     "sample": "เสียงระฆังดังขึ้น [drawn out 2.5] หง่าง แล้วพระทุกรูปก็ลุกขึ้นพร้อมกัน",
     "plain": "เสียงระฆังดังขึ้น หง่างงงงง แล้วพระทุกรูปก็ลุกขึ้นพร้อมกัน"},
]

# Eleven v4 tags OmniVoice cannot perform: skipped (with a warning), never read aloud.
UNSUPPORTED_EXAMPLES = {
    "sound effects": ["[thunder rumbling]", "[footsteps]", "[door creaking]", "[clapping]", "[dog barking]",
                      "[owl hooting]", "[zipper opening]"],
    "accents": ["[British accent]", "[French accent]", "[Australian accent]", "[Irish accent]"],
    "characters": ["[pirate voice]", "[like a sports commentator]", "[a tired detective who has heard it all before]"],
}
SOUND_EFFECT_WORDS = {
    "thunder", "rumbling", "footsteps", "footstep", "door", "creaking", "clapping", "applause", "barking",
    "hooting", "zipper", "snapping", "explosion", "gunshot", "rain", "wind", "music", "bell", "knocking",
}

# ---------------------------------------------------------------- lookups


def _norm(s: str) -> str:
    s = " ".join(s.strip().split())
    return s.lower() if s.isascii() else s


SOUND_TAGS: Dict[str, str] = {}   # name -> OmniVoice token
MOOD_TAGS: Dict[str, str] = {}    # name -> catalog key
SPEED_NAMES: Dict[str, float] = {}
PAUSE_NAMES: Dict[str, float] = {}
RESET_NAMES = set()
VOICE_RESET_NAMES = set()
MOOD_CLIPS: Dict[str, List[str]] = {}  # catalog key -> clip names to try

for _t in TAGS:
    names = [_t["tag"].strip("[]")] + _t.get("aliases", [])
    if _t["kind"] == "mood":
        MOOD_CLIPS[_t["key"]] = _t["clips"]
    for n in names:
        n = _norm(n)
        if _t["kind"] == "sound":
            SOUND_TAGS[n] = _t["value"]
        elif _t["kind"] == "mood":
            MOOD_TAGS[n] = _t["key"]
        elif _t["kind"] == "speed":
            SPEED_NAMES[n] = _t["value"]
        elif _t["kind"] == "pause" and not any(ch.isdigit() for ch in n):
            PAUSE_NAMES[n] = _t["value"]
        elif _t["kind"] == "reset":
            RESET_NAMES.add(n)
        elif _t["kind"] == "voice-reset":
            VOICE_RESET_NAMES.update({n, n.replace(" ", "")})
VOICE_RESET_NAMES.update({"เสียง หลัก", "เสียง ผู้เล่า"})


def mood_candidates(name: str) -> List[str]:
    """Clip names to try for a mood tag, best first: [excited] -> excited, ตื่นเต้น, ดีใจ."""
    if not name:
        return []
    out = [name]
    key = MOOD_TAGS.get(_norm(name))
    if key:
        out += MOOD_CLIPS[key]
    seen, uniq = set(), []
    for c in out:
        if _norm(c) not in seen:
            seen.add(_norm(c))
            uniq.append(c)
    return uniq


def english_mood_for_clip(clip: str) -> str:
    """'ดีใจ' -> 'happy' (the tag to show on a button); unknown names stay as they are."""
    key = MOOD_TAGS.get(_norm(clip))
    if key:
        return next(t["tag"].strip("[]") for t in TAGS if t["key"] == key)
    return clip


def guide_payload() -> dict:
    return {"groups": GROUPS, "tags": TAGS, "unsupported": UNSUPPORTED_EXAMPLES}
