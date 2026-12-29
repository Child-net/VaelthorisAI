# Indítás Google Colabban (4 lépés)

1. **GPU + Colab megnyitása:** Töltsd fel a 4 fájlt egy GitHub repóba. Nyiss egy új notebookot a <https://colab.research.google.com> oldalon (File -> Open notebook -> GitHub fül -> a repód). Ha nincs notebook a repóban, hozz létre újat. Utána: *Futtatókörnyezet -> Futtatókörnyezet típusának módosítása -> **T4 GPU***.

2. **Drive csatolás + telepítés** (az első cellába):
   ```python
   from google.colab import drive, userdata
   import os
   drive.mount('/content/drive')                      # ide mentődnek a checkpointok
   # Opcionális: HF Hub mentés. Colab bal oldali kulcs ikon (Secrets) -> HF_TOKEN (írási jogú) -> Notebook access: BE
   os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
   !git clone https://github.com/FELHASZNALO/REPO.git && cd REPO && pip install -q -r requirements.txt
   ```

3. **Tanítás indítása** (új cellába). Első indításkor először a saját tokenizert tanítja a streamből, utána jön a tanítás, 500 lépésenként ment:
   ```python
   %cd REPO
   !python train.py
   ```
   Ha a Colab lecsatlakozik: nyisd meg újra, futtasd le a 2. és 3. lépést ugyanúgy, és **automatikusan onnan folytatja**, ahol abbahagyta (Drive-ról vagy HF Hubról).

4. **Beszélgetés a saját AI-oddal** (tanítás közben is, 500. lépés után; vagy leállítás után):
   ```python
   !python chat.py        # vagy: !python chat.py --raw
   ```
   (Interaktív input Colabban nem mindig működik a `!` cellában. Ilyenkor terminálban futtasd, vagy használd: `%run chat.py`.)

**Tippek:** Az alapbeállítás ~33M paraméteres modell (T4-re, fp16). OOM esetén: `--batch_size 8 --grad_accum 8`. A tanítási adat: magyar és angol FineWeb + Wikipedia, mindez `streaming=True`-val, lemezre letöltés nélkül.
