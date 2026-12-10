# ULTIIVS 통역 모바일 앱 (Android)

통역 서버(`backend/`)를 원격으로 조작하는 앱입니다. 네이티브 WebView 셸(`MainActivity.java`)과 UI(`app/src/main/assets/index.html`)로 구성됩니다.

- 설정: 서버 주소, API 토큰(`INTERPRETER_API_TOKEN`)
- 회의 투입: 회의 링크, 언어 2개, 캐릭터, 표시 이름, 브리핑 → `POST /api/meetings`
- 실시간 통역 피드: `WS /api/meetings/{id}/events`, 재연결 시 transcript로 복구
- "지금 통역"(`interpret-now`), "회의 종료"(`end`) → 이중 언어 회의록 표시·공유, 최근 20건 보관

## 빌드

```bash
cd mobile/android
echo "sdk.dir=$ANDROID_HOME" > local.properties
gradle assembleRelease   # app/build/outputs/apk/release/app-release.apk
```

릴리스 APK는 디버그 키로 서명됩니다(사이드로드용). 스토어 배포 시 별도 키스토어로 서명하세요.

## 서버 실행

휴대폰이 접근할 수 있도록 0.0.0.0으로 실행합니다.

```bash
cd backend && uvicorn app.main:app --host 0.0.0.0 --port 8000
```
