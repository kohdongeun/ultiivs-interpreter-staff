# ULTIIVS 통역 — Windows PC 프로그램

통역 서버와 화면을 한 프로그램으로 묶은 것입니다. 설치한 PC가 곧 서버라서 별도 서버가 필요 없습니다.

- 실행하면 창이 열리고, 처음 한 번 Claude API 키를 입력합니다. 키는 `%LOCALAPPDATA%\ULTIIVS\settings.json`에 저장됩니다.
- 통역사는 PC의 Chrome으로 회의에 입장합니다. Chrome이 없으면 Edge를 씁니다.
- 회의록은 `%LOCALAPPDATA%\ULTIIVS\minutes`, 로그는 `...\logs\ultiivs.log`에 저장됩니다.
- 음성 인식 모델(약 500MB)은 처음 회의할 때 `...\models`에 내려받습니다.
- 휴대폰 앱으로도 조작할 수 있습니다. 설정 화면에 나오는 주소를 앱에 입력하세요 (같은 Wi-Fi).

## 빌드

GitHub Actions(`.github/workflows/windows-desktop.yml`)가 Windows에서 빌드합니다. 순서는 PyInstaller, 자체 점검(`ULTIIVS.exe --selftest`), Inno Setup 설치 파일입니다.

직접 빌드하려면 아래를 실행합니다.

```bash
pip install -r backend/requirements.txt -r desktop/requirements.txt
pyinstaller desktop/ultiivs.spec --noconfirm
iscc desktop\installer.iss
```

결과물은 `dist\ULTIIVS-Interpreter-Setup-<버전>.exe`입니다.

소스에서 바로 실행하려면 `python desktop/ultiivs_desktop.py`를 쓰면 됩니다.
