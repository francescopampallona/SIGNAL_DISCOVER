TV terrestre DVB-T / DVB-T2
==========================

Il programma usa il ricevitore Windows x64 **DecDVB-T 0.5.2**, progetto originale
https://github.com/CasualArclamp/DecDVB-T/releases/tag/v0.5.2 .
`tools/install_decdvbt.py` scarica l'archivio ufficiale, ne verifica SHA256 ed
estrae solo CLI, README e licenza GPL-3.0-or-later. Nessun driver viene modificato.
Il decoder esegue le ottimizzazioni AVX2 se disponibili sulla CPU.

Il modulo `signal_discover/tv_runtime.py` invoca esclusivamente `decode`.
L'acquisizione predefinita usa la stessa libreria nativa libhackrf della radio FM:
**20 MS/s, filtro analogico 15 MHz, LO 1 MHz sopra il canale**. I campioni signed
I,Q sono inoltrati senza conversioni o ricampionamento Python su una connessione
TCP locale 127.0.0.1; DecDVB-T applica l'offset di -1 MHz e ricampiona nel suo DSP.
Questo conserva il canale TV da 8 MHz dentro la parte piatta del filtro. La CLI
HackRF diretta usava 10 MS/s e un filtro da circa 7,5 MHz, con bordi attenuati.

Il backend nativo conserva seriale e guadagni dell'app, disattiva RF amp e
alimentazione antenna, e condivide il lock libhackrf con gli altri ricevitori.
Il dispositivo viene aperto solo dopo la connessione del decoder. La coda IQ
è limitata a 16 MiB: un sovraccarico interrompe la sessione con un errore, evitando
di interpretare campioni discontinui come assenza di segnali. Il risultato espone
`hardware_stats`: byte ricevuti/inoltrati/persi, velocità misurata, RMS AC in LSB,
livello dBFS, media I/Q e clipping. Il contatore di perdita riguarda la coda
applicativa; non può rilevare da solo perdite interne al dispositivo USB.

Il vecchio ingresso diretto è disponibile esclusivamente su richiesta esplicita
con `receiver_backend="direct"` nelle API probe/play; non esiste fallback nascosto.
Questo ingresso legacy richiede un solo HackRF collegato e verifica il seriale
prima di lanciare la CLI che sceglie il primo dispositivo. Il coordinatore
dell'interfaccia evita sessioni RF simultanee.

La ricerca accetta programmi realmente letti nelle tabelle MPEG-TS PAT, PMT e SDT
con CRC corretto; non assegna i nomi Rai in base alla sola frequenza. Il sistema
DVB-T/T2 viene indicato soltanto dopo i messaggi di sincronizzazione del decoder.
Il flag `encrypted` riporta la segnalazione CA nelle tabelle; non è una prova
crittografica né comporta decifratura. La CLI seleziona il primo data PLP del
DVB-T2; multiplex con altri PLP possono richiedere un'estensione della selezione.

Riproduzione continua: la CLI Rust distribuita non può aprire una named pipe
Windows come file di output (usa CREATE_ALWAYS). Il ricevitore scrive quindi un
file temporaneo **sparse NTFS**. Il lettore libera i blocchi già consumati con
FSCTL_SET_ZERO_DATA ogni 4 MiB, senza modificare la posizione dello scrittore.
La dimensione logica del file continua a crescere, mentre l'occupazione fisica
resta legata al solo arretrato. Un arretrato oltre 64 MiB ferma la sessione con un
errore esplicito. Una cartella temporanea senza supporto sparse viene rifiutata.
A stop, fine o errore il processo viene terminato e il file temporaneo eliminato.
Non si interrompe periodicamente la ricezione e non viene conservata una
registrazione del programma.

Verifiche offline effettuate sul sistema:

- DVB-T sintetico QPSK 1/2 2K: 5.387 pacchetti TS, nome e provider letti.
- DVB-T2 sintetico 32K 256-QAM ruotata 2/3: 51.928 pacchetti TS e 9,76 MB
  passati al callback, 2,6 s di segnale elaborati in circa 1 s.
- Spool: 8 MiB scritti e letti identici, allocazione fisica ridotta a zero;
  lo stesso scrittore ha continuato correttamente e il file è stato cancellato.
- Catena completa video/audio: TS sintetico MPEG-2/MP2 da 40 Mbit/s, codificato
  su file IQ DVB-T2 32K/256-QAM e ricevuto dal decoder, poi riprodotto da
  TSPlayer/FFmpeg. Verificati 34,71 MB TS, 74 fotogrammi video e 283.920 frame
  audio stereo, nessun pacchetto perso con coda del lettore da 16 MiB.
- Nuovo ingresso TCP: IQ sintetico a 20 MS/s con offset di -1 MHz, inviato
  a velocità reale, 51.928 pacchetti TS e servizio DVB-T2 decodificati. L'intero
  adattatore nativo verificato con una sorgente sostitutiva su file conserva i
  bytes signed I/Q, legge il servizio e chiude sorgente, socket e processo.

Questi test con IQ generati su file non sono prove di ricezione radio locale.

Verifica RF del nuovo backend: 12 secondi per prova su 602 MHz (guadagni 32/32 e
40/32) e 626 MHz (40/32), circa 481 MB IQ per prova, nessuna perdita nella coda
e nessun clipping ADC. Nella posizione/antenna della prova non sono stati letti
servizi TS né una sincronizzazione TPS/L1 completa. Le varianti offline su IQ
reali con rimozione DC o coniugazione non hanno prodotto servizi; nessuna
trasformazione sperimentale è quindi applicata alla ricezione normale.
