Do zbudowania i uruchomienia aplikacji potrzebny jest Docker Compose. Przy pierwszym uruchomieniu należy skopiować plik .env.example do .env i ustawić w nim hasło (zmienna POSTGRES_PASSWORD). Następnie w katalogu projektu należy wykonać polecenie:

```
docker compose up --build
```

Polecenie buduje obraz aplikacji i uruchamia ją wraz z bazą danych PostgreSQL. Przy pierwszym uruchomieniu baza jest wypełniana automatycznie danymi z pliku database/stocks.sql.gz dołączonego w repozytorium. Zrzut bazy zawiera historyczne dane giełdowe, wiadomości finansowe i zapisane oceny sentymentu.

Uruchomiona aplikacja jest dostępna pod adresem: http://localhost:5001. Początkowo katalog wytrenowanych modeli jest pusty. Aby wytrenować model, należy wyszukać spółkę, wybrać konfigurację modelu i kliknąć wytrenuj model.

Pobieranie wiadomości finansowych z API wymaga uzupełnienia zmiennych ALPACA_API_KEY i ALPACA_SECRET_KEY w pliku .env.
