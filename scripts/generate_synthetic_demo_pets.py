
"""Generate 30 fully synthetic Malaysian rescue demo profiles and score them with the trained LightGBM bundle."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from app import server as S

STATES = {41326: "Selangor", 41401: "Kuala Lumpur", 41327: "Pulau Pinang", 41336: "Johor", 41330: "Perak",
          41345: "Sabah", 41342: "Sarawak", 41324: "Melaka", 41332: "Negeri Sembilan", 41335: "Pahang",
          41325: "Kedah", 41361: "Terengganu", 41367: "Kelantan"}

# (name, type, age, breed1, breedname, gender, size, fur, vacc, dew, ster, health, qty, fee, state, photos, solo, photo_key, desc_en, desc_bm)
P = [
 ("Kacang", 1, 30, 307, "Malaysian Local Mixed (Kampung Dog)", 1, 2, 1, 2, 2, 2, 2, 1, 0, 41326, 2, True, "dog_kampung_tan",
  "Kacang was found limping near a pasar malam in Shah Alam and is recovering from a small leg wound. Gentle, food-motivated, and learning to trust people. Needs vaccination, deworming and neutering.",
  "Kacang ditemui berjalan tempang berhampiran pasar malam di Shah Alam dan sedang pulih daripada luka kecil di kaki. Lembut, suka makanan, dan sedang belajar mempercayai manusia. Perlukan vaksin, rawatan cacing dan dikembiri."),
 ("Arang", 1, 54, 307, "Malaysian Local Mixed (Kampung Dog)", 1, 2, 1, 2, 1, 2, 1, 1, 0, 41336, 3, True, "dog_black_tan",
  "Arang is a calm black-and-tan kampung dog who waited months at a small Johor foster home. Good with older children, walks well on a leash, still needs his core vaccines and neutering.",
  "Arang ialah anjing kampung hitam dan sawo matang yang tenang, menunggu berbulan-bulan di rumah jagaan kecil di Johor. Baik dengan kanak-kanak, berjalan baik bertali, masih perlukan vaksin asas dan dikembiri."),
 ("Boba", 1, 3, 307, "Malaysian Local Mixed (Kampung Dog)", 2, 1, 1, 2, 2, 3, 1, 1, 0, 41327, 1, True, "dog_puppy_brown",
  "Boba is one of a rescued roadside litter in Penang. Playful, curious, and ready for her first vaccines and deworming before adoption.",
  "Boba ialah salah seekor anak anjing yang diselamatkan di tepi jalan di Pulau Pinang. Suka bermain, ingin tahu, dan sedia untuk vaksin pertama dan rawatan cacing sebelum diambil."),
 ("Salji", 1, 108, 307, "Malaysian Local Mixed (Kampung Dog)", 2, 2, 2, 1, 1, 1, 1, 1, 0, 41401, 4, False, "dog_white_senior",
  "Salji is a sweet senior girl surrendered when her family moved overseas. Fully vaccinated and spayed, she loves naps in the sun and slow evening walks.",
  "Salji ialah anjing warga emas yang comel, diserahkan apabila keluarganya berpindah ke luar negara. Sudah divaksin dan dimandulkan sepenuhnya, dia suka tidur di bawah cahaya matahari dan berjalan perlahan pada waktu petang."),
 ("Harimau", 1, 24, 307, "Malaysian Local Mixed (Brindle Kampung Dog)", 1, 3, 1, 2, 2, 2, 1, 1, 0, 41330, 0, True, "dog_brindle",
  "Harimau, a brindle kampung dog, was rescued from an empty lot in Ipoh. Loyal and alert, he would make a great guard companion. Needs vaccination, deworming and neutering.",
  "Harimau, anjing kampung belang, diselamatkan dari tanah kosong di Ipoh. Setia dan peka, dia sesuai menjadi teman pengawal. Perlukan vaksin, rawatan cacing dan dikembiri."),
 ("Oyen", 2, 14, 266, "Domestic Short Hair (Ginger Tabby)", 1, 2, 1, 2, 2, 2, 1, 1, 0, 41326, 3, True, "cat_ginger_tabby",
  "Oyen is a chatty ginger tabby rescued from a restaurant back lane in Petaling Jaya. Loves chin scratches and sunny windowsills. Needs vaccination, deworming and neutering.",
  "Oyen ialah kucing oren belang yang suka bersuara, diselamatkan dari lorong belakang restoran di Petaling Jaya. Suka diusap dagu dan duduk di tepi tingkap yang panas. Perlukan vaksin, rawatan cacing dan dikembiri."),
 ("Comel", 2, 20, 266, "Domestic Short Hair (Calico)", 2, 2, 1, 1, 1, 2, 1, 1, 0, 41401, 2, False, "cat_calico",
  "Comel is a gentle calico who came to the shelter with her sister. Vaccinated and dewormed, she is waiting for spaying and a quiet home with a sunny corner.",
  "Comel ialah kucing calico yang lembut, datang ke pusat perlindungan bersama adiknya. Sudah divaksin dan dirawat cacing, dia menunggu untuk dimandulkan dan rumah yang tenang dengan sudut yang cerah."),
 ("Tux", 2, 8, 266, "Domestic Short Hair (Tuxedo)", 1, 1, 1, 2, 1, 2, 1, 1, 0, 41327, 2, True, "cat_tuxedo",
  "Tux is a dapper tuxedo kitten found sheltering under a staircase in George Town. Confident, playful, and learning to use the litter tray.",
  "Tux ialah anak kucing tuxedo yang kemas, ditemui berlindung di bawah tangga di George Town. Yakin, suka bermain, dan sedang belajar menggunakan dulang pasir."),
 ("Abu", 2, 72, 266, "Domestic Short Hair (Grey Tabby)", 1, 2, 1, 3, 3, 3, 2, 1, 0, 41345, 1, True, "cat_grey_tabby_2",
  "Abu is a quiet grey tabby senior found near a Kota Kinabalu market with a scratched ear. His medical history is unknown, and he is slowly warming up to volunteers.",
  "Abu ialah kucing kelabu belang warga emas yang pendiam, ditemui berhampiran pasar di Kota Kinabalu dengan telinga tercalar. Sejarah perubatannya tidak diketahui, dan dia perlahan-lahan mula mesra dengan sukarelawan."),
 ("Jingga", 2, 2, 266, "Domestic Short Hair (Orange and White)", 2, 1, 1, 2, 2, 3, 1, 1, 0, 41342, 2, True, "cat_kitten_orange",
  "Jingga is a tiny orange-and-white kitten rescued from a drain in Kuching. Bottle-fed by a solo rescuer, she purrs loudly and needs her first vaccines.",
  "Jingga ialah anak kucing oren dan putih yang kecil, diselamatkan dari longkang di Kuching. Diberi susu botol oleh penyelamat individu, dia berdengkur kuat dan perlukan vaksin pertama."),
 ("Kopi", 1, 42, 307, "Malaysian Local Mixed (Kampung Dog)", 1, 2, 1, 1, 2, 2, 1, 1, 50, 41324, 3, False, "dog_kampung_tan",
  "Kopi is a coffee-coloured kampung dog from Melaka who greets everyone with a wagging tail. Vaccinated, but still needs deworming and neutering.",
  "Kopi ialah anjing kampung berwarna kopi dari Melaka yang menyambut semua orang dengan ekor yang bergoyang. Sudah divaksin, tetapi masih perlukan rawatan cacing dan dikembiri."),
 ("Belang", 1, 18, 307, "Malaysian Local Mixed (Brindle Kampung Dog)", 2, 2, 1, 2, 1, 2, 1, 1, 0, 41332, 2, True, "dog_brindle",
  "Belang is an energetic brindle girl rescued near Seremban. She knows sit, loves fetch, and needs her vaccination and spay before adoption.",
  "Belang ialah anjing betina belang yang cergas, diselamatkan berhampiran Seremban. Dia tahu arahan duduk, suka bermain kejar bola, dan perlukan vaksin serta dimandulkan sebelum diambil."),
 ("Teddy", 1, 84, 307, "Malaysian Local Mixed (Kampung Dog)", 1, 3, 2, 3, 3, 2, 1, 1, 0, 41335, 0, True, "dog_white_senior",
  "Teddy is a fluffy cream senior found wandering near Kuantan. Gentle and quiet, his vaccination history is unknown and he needs neutering and a senior check-up.",
  "Teddy ialah anjing warga emas berwarna krim yang berbulu lebat, ditemui merayau berhampiran Kuantan. Lembut dan pendiam, sejarah vaksinnya tidak diketahui dan dia perlukan dikembiri serta pemeriksaan warga emas."),
 ("Bruno", 1, 36, 307, "Malaysian Local Mixed (Kampung Dog)", 1, 3, 1, 2, 2, 2, 3, 1, 0, 41325, 1, True, "dog_black_tan",
  "Bruno was rescued after a road accident near Alor Setar and needs surgery and recovery care. Despite his injury he is calm and affectionate with his foster carer.",
  "Bruno diselamatkan selepas kemalangan jalan raya berhampiran Alor Setar dan perlukan pembedahan serta penjagaan pemulihan. Walaupun cedera, dia tenang dan manja dengan penjaga jagaannya."),
 ("Milo", 1, 4, 307, "Malaysian Local Mixed (Kampung Dog)", 1, 1, 1, 2, 2, 3, 1, 1, 0, 41361, 2, True, "dog_puppy_brown",
  "Milo is a brown puppy rescued with his siblings from a drain in Kuala Terengganu. Bouncy, curious and good with other dogs.",
  "Milo ialah anak anjing coklat yang diselamatkan bersama adik-beradiknya dari longkang di Kuala Terengganu. Cergas, ingin tahu dan baik dengan anjing lain."),
 ("Halia", 2, 30, 266, "Domestic Short Hair (Ginger Tabby)", 2, 2, 1, 2, 1, 2, 1, 1, 0, 41336, 2, False, "cat_ginger_tabby",
  "Halia is a ginger tabby girl from a Johor Bahru community colony. Shy at first, then very affectionate. Needs vaccination and spaying.",
  "Halia ialah kucing betina oren belang dari koloni komuniti di Johor Bahru. Pemalu pada mulanya, kemudian sangat manja. Perlukan vaksin dan dimandulkan."),
 ("Susu", 2, 48, 265, "Domestic Medium Hair (Calico)", 2, 2, 2, 1, 1, 1, 1, 1, 0, 41326, 4, False, "cat_calico",
  "Susu is a fluffy calico adult who is fully vaccinated and spayed. She enjoys brushing and quiet company, ideal for a calm household.",
  "Susu ialah kucing calico dewasa berbulu lebat yang telah divaksin dan dimandulkan sepenuhnya. Dia suka diberus dan teman yang tenang, sesuai untuk rumah yang damai."),
 ("Dutah", 2, 16, 266, "Domestic Short Hair (Tuxedo)", 1, 2, 1, 2, 2, 2, 1, 1, 0, 41330, 1, True, "cat_tuxedo",
  "Dutah is a tuxedo boy rescued from a construction site in Ipoh. Playful with feather toys and getting braver every day.",
  "Dutah ialah kucing jantan tuxedo yang diselamatkan dari tapak pembinaan di Ipoh. Suka bermain dengan mainan bulu dan semakin berani setiap hari."),
 ("Kelabu", 2, 10, 266, "Domestic Short Hair (Grey Tabby)", 2, 1, 1, 2, 2, 2, 1, 1, 0, 41401, 0, True, "cat_grey_tabby",
  "Kelabu is a grey tabby youngster found in a parking lot in Cheras. Needs photos, vaccination, deworming and spaying.",
  "Kelabu ialah kucing kelabu belang muda yang ditemui di tempat letak kereta di Cheras. Perlukan gambar, vaksin, rawatan cacing dan dimandulkan."),
 ("Limau", 2, 3, 266, "Domestic Short Hair (Orange and White)", 1, 1, 1, 2, 2, 3, 2, 1, 0, 41367, 1, True, "cat_kitten_orange",
  "Limau is an orange kitten recovering from a minor eye infection in Kota Bharu. Sweet and sleepy, he needs treatment, vaccines and deworming.",
  "Limau ialah anak kucing oren yang sedang pulih daripada jangkitan mata ringan di Kota Bharu. Comel dan suka tidur, dia perlukan rawatan, vaksin dan rawatan cacing."),
 ("Pandan", 1, 60, 307, "Malaysian Local Mixed (Kampung Dog)", 2, 2, 1, 1, 1, 2, 1, 1, 0, 41326, 3, False, "dog_kampung_tan",
  "Pandan is a tan kampung girl who has waited a long time at a Selangor shelter. Calm, house-trained, and wonderful with children.",
  "Pandan ialah anjing kampung betina berwarna sawo matang yang telah lama menunggu di pusat perlindungan Selangor. Tenang, terlatih di rumah, dan sangat baik dengan kanak-kanak."),
 ("Bayang", 1, 26, 307, "Malaysian Local Mixed (Kampung Dog)", 1, 2, 1, 2, 1, 1, 1, 1, 0, 41401, 2, True, "dog_black_tan",
  "Bayang is a shy black-and-tan boy rescued from a busy road in Kepong. He is learning that people can be kind and needs his vaccinations.",
  "Bayang ialah anjing jantan hitam dan sawo matang yang pemalu, diselamatkan dari jalan sibuk di Kepong. Dia sedang belajar bahawa manusia boleh bersikap baik dan perlukan vaksin."),
 ("Roti", 1, 7, 307, "Malaysian Local Mixed (Brindle Kampung Dog)", 2, 1, 1, 2, 2, 3, 1, 1, 0, 41327, 3, False, "dog_brindle",
  "Roti is a brindle puppy from Penang with a big personality. Loves chewing toys and needs vaccines and deworming.",
  "Roti ialah anak anjing belang dari Pulau Pinang yang bersemangat. Suka mengunyah mainan dan perlukan vaksin serta rawatan cacing."),
 ("Awan", 1, 96, 307, "Malaysian Local Mixed (Kampung Dog)", 1, 3, 2, 1, 1, 1, 2, 1, 0, 41342, 2, False, "dog_white_senior",
  "Awan is a gentle senior recovering from a minor skin wound in Kuching. Fully vaccinated and neutered, he just wants a soft bed and company.",
  "Awan ialah anjing warga emas yang lembut, sedang pulih daripada luka kulit ringan di Kuching. Sudah divaksin dan dikembiri sepenuhnya, dia hanya mahukan katil empuk dan teman."),
 ("Koko", 1, 15, 307, "Malaysian Local Mixed (Kampung Dog)", 2, 2, 1, 2, 2, 2, 1, 1, 0, 41345, 1, True, "dog_puppy_brown",
  "Koko is a young chocolate-brown kampung dog from Sandakan. Friendly with everyone and needs vaccination, deworming and spaying.",
  "Koko ialah anjing kampung muda berwarna coklat gelap dari Sandakan. Mesra dengan semua orang dan perlukan vaksin, rawatan cacing dan dimandulkan."),
 ("Mango", 2, 26, 266, "Domestic Short Hair (Ginger Tabby)", 1, 2, 1, 1, 2, 2, 1, 1, 0, 41324, 2, True, "cat_ginger_tabby",
  "Mango is a ginger tabby boy from Melaka who loves cardboard boxes. Vaccinated, but still needs deworming and neutering.",
  "Mango ialah kucing jantan oren belang dari Melaka yang suka kotak kadbod. Sudah divaksin, tetapi masih perlukan rawatan cacing dan dikembiri."),
 ("Tompok", 2, 60, 266, "Domestic Short Hair (Calico)", 2, 2, 1, 3, 1, 2, 1, 1, 0, 41332, 2, True, "cat_calico",
  "Tompok is a calm calico senior from Seremban whose vaccine history is unknown. She enjoys sunny spots and gentle brushing.",
  "Tompok ialah kucing calico warga emas yang tenang dari Seremban, sejarah vaksinnya tidak diketahui. Dia suka tempat yang cerah dan diberus dengan lembut."),
 ("Putih", 2, 12, 266, "Domestic Short Hair (Tuxedo)", 2, 1, 1, 2, 1, 2, 1, 1, 0, 41335, 3, False, "cat_tuxedo",
  "Putih is a young tuxedo girl from Kuantan who purrs the moment she is petted. Needs vaccination and spaying.",
  "Putih ialah kucing tuxedo betina muda dari Kuantan yang berdengkur sebaik sahaja dibelai. Perlukan vaksin dan dimandulkan."),
 ("Asap", 2, 40, 266, "Domestic Short Hair (Grey Tabby)", 1, 2, 1, 2, 2, 1, 1, 1, 0, 41336, 2, True, "cat_grey_tabby",
  "Asap is a grey tabby rescued from a flooded area in Johor. Neutered, but still needs vaccination and deworming.",
  "Asap ialah kucing kelabu belang yang diselamatkan dari kawasan banjir di Johor. Sudah dikembiri, tetapi masih perlukan vaksin dan rawatan cacing."),
 ("Peach", 2, 4, 266, "Domestic Short Hair (Orange and White)", 2, 1, 1, 2, 2, 3, 1, 1, 0, 41401, 2, True, "cat_kitten_orange",
  "Peach is a playful orange-and-white kitten from a Kuala Lumpur flat corridor. Loves chasing strings and needs her first vaccines.",
  "Peach ialah anak kucing oren dan putih yang suka bermain dari koridor pangsapuri di Kuala Lumpur. Suka mengejar tali dan perlukan vaksin pertama."),
]
assert len(P) == 30

out = []
for i, (name, typ, age, b1, bname, gender, size, fur, vacc, dew, ster, health, qty, fee, state, photos, solo, pkey, den, dbm) in enumerate(P, 1):
    row = {"Name": name, "Type": typ, "Age": age, "Breed1": b1, "Breed2": 0, "Gender": gender,
           "Color1": 1, "Color2": 0, "Color3": 0, "MaturitySize": size, "FurLength": fur,
           "Vaccinated": vacc, "Dewormed": dew, "Sterilized": ster, "Health": health, "Quantity": qty,
           "Fee": float(fee), "State": state, "VideoAmt": 0, "PhotoAmt": photos, "Description": den}
    # v4: diverse classical ensemble (LightGBM + HistGradientBoosting + Logistic Regression)
    pred = S.score_payload(dict(row, is_solo_rescuer=solo), explain=False)
    p_ls = float(pred["p_long_stay"])
    ed = float(pred["expected_days"])
    cp = S.localize_care_plan(S.build_care_plan(row, p_ls, ed, is_solo_rescuer=solo))
    out.append({
        "PetID": f"synthetic-{i:02d}",
        "Name": name, "Type": typ, "Species": "Dog" if typ == 1 else "Cat",
        "Age": age, "Breed1": b1, "BreedName": bname, "Gender": gender,
        "MaturitySize": size, "FurLength": fur, "Vaccinated": vacc, "Dewormed": dew, "Sterilized": ster,
        "Health": health, "Quantity": qty, "Fee": float(fee), "State": state, "StateName": STATES[state],
        "PhotoAmt": photos, "VideoAmt": 0, "Description": den, "DescriptionBM": dbm,
        "is_solo_rescuer": solo, "is_synthetic": True,
        "image_path": f"/static/pets/{pkey}.jpg",
        "p_long_stay": round(p_ls, 4), "expected_days": round(ed, 1),
        "care_plan": cp,
    })

out.sort(key=lambda x: x["care_plan"]["urgency_score"], reverse=True)
# Keep the six featured cards visually distinct: swap photos only between pets of the same species.
_by_id = {p["PetID"]: p for p in out}
if len({p["image_path"] for p in out[:6]}) < 6 and "synthetic-12" in _by_id and "synthetic-24" in _by_id:
    a, b = _by_id["synthetic-12"], _by_id["synthetic-24"]  # both kampung-type dogs
    a["image_path"], b["image_path"] = b["image_path"], a["image_path"]
(BASE / "artifacts" / "synthetic_demo_pets.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
print("wrote", len(out))
for p in out[:8]:
    print(p["PetID"], p["Name"], p["Species"], p["StateName"], p["care_plan"]["urgency_score"], p["image_path"], p["p_long_stay"])
top6 = [p["image_path"] for p in out[:6]]
print("top6 unique images:", len(set(top6)) == 6, top6)
print("dogs", sum(p["Species"] == "Dog" for p in out), "cats", sum(p["Species"] == "Cat" for p in out), "states", len({p["StateName"] for p in out}))
