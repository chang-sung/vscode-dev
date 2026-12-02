using LinerScan.Imaging;
using LinerScan.Networking;
using System;
using System.Diagnostics;
using System.IO;
using System.Drawing;
using System.Linq;
using System.Windows.Forms;
using LinerScan.Cameras;
using LinerScan.Inference;
using OpenCvSharp;
using OpenCvSharp.Extensions;
using ActProgType64Lib;
using Newtonsoft.Json;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using System.Runtime.InteropServices;
using Timer = System.Windows.Forms.Timer;

namespace LinerScan
{
    public partial class MainForm : Form
    {
        private ImageClassifier classifier;

        private Rectangle roi1_A;
        private Rectangle roi1_B;
        private Rectangle roi2_A;
        private Rectangle roi2_B;
        //public ActProgType PLC;
        // PLC COM 객체는 생성부터 종료까지 이 전용 STA 스레드만 사용합니다.
        private ActProgType64 PLC;
        private Thread plcThread;
        private readonly ManualResetEventSlim plcStop = new ManualResetEventSlim(false);
        // PLC 감시 주기(ms). 디자이너 타이머와 독립적으로 설정합니다.
        private const int PlcPollIntervalMilliseconds = 100;
        // 검사 실패한 요청은 PLC 시작 비트가 OFF될 때까지 다시 실행하지 않습니다.
        // 이 배열은 PLC 전용 스레드에서만 사용합니다.
        private readonly bool[] inspectionFailedAwaitingReset = new bool[3];
        private volatile bool closing;
        private bool shutdownComplete;

        private CameraManager cameraManager;
        private readonly Timer cameraStatusTimer = new Timer { Interval = 500 };
        private readonly DateTime?[] cameraMissingSince = new DateTime?[3];
        private readonly DateTime[] lastReconnectAttempt = new DateTime[3];
        private readonly bool[] awaitingRecovery = new bool[3];
        private readonly int[] streamUsers = new int[3];
        private readonly bool[] firstFrameLogged = new bool[3];
        private readonly bool[] firstRawFrameLogged = new bool[3];
        private static readonly TimeSpan CameraLostDelay = TimeSpan.FromSeconds(2);
        private static readonly TimeSpan CameraRetryInterval = TimeSpan.FromSeconds(30);
        private bool exitRequested = false;


        public MainForm()
        {
            InitializeComponent();

            notifyIcon1.DoubleClick += (s, e) => RestoreWindow();
            var trayMenu = new ContextMenuStrip(components);

            trayMenu.Items.Add("열기", null, (s, e) => RestoreWindow());

            trayMenu.Items.Add("종료", null, (s, e) =>
            {
                exitRequested = true;
                Close();
            });

            notifyIcon1.ContextMenuStrip = trayMenu;

            TcpImgSender.Logger = LogText;   // ✅ 추가: TcpImgSender 로그가 tb_logbox + 파일로 저장됨

            // ✅ 프로그램 켜질 때 미리 연결
            TcpImgSender.Start("192.168.3.100", 9000);

            string modelPath = Path.Combine(Application.StartupPath, "best_classifier.onnx");
            classifier = new ImageClassifier(modelPath);
            LoadRoiFromConfig(); // ROI 정보 불러오기

        }

        private void MainForm_Shown(object sender, EventArgs e)
        {
            if (plcThread != null || closing) return;
            InitializeCameras();
            plcThread = new Thread(PlcWorker) { IsBackground = true, Name = "PLC inspection" };
            plcThread.SetApartmentState(ApartmentState.STA);
            plcThread.Start();
        }

        // 종료 중에는 UI 갱신을 예약하지 않습니다.
        private void PostUI(Action action)
        {
            if (closing || IsDisposed || !IsHandleCreated) return;
            try
            {
                if (InvokeRequired)
                    BeginInvoke(new Action(() => { if (!closing && !IsDisposed) action(); }));
                else
                    action();
            }
            catch (InvalidOperationException) when (closing || IsDisposed || !IsHandleCreated) { }
        }

        private void SetPlcStatus(string text, Color color)
        {
            PostUI(() => { labelStatus.Text = text; labelStatus.ForeColor = color; });
        }

        private void PlcWorker()
        {
            try
            {
                if (!ConnectPLC()) return;
                while (!plcStop.IsSet)
                {
                    PollPLC();
                    if (plcStop.Wait(PlcPollIntervalMilliseconds)) break;
                }
            }
            catch (OperationCanceledException) when (plcStop.IsSet) { }
            catch (Exception ex)
            {
                SetPlcStatus("PLC 감시 중 오류: " + ex.Message, Color.Red);
                LogText("PLC 감시 중단: " + ex.Message);
            }
            finally
            {
                if (PLC != null)
                {
                    try { PLC.Close(); }
                    catch (Exception ex) { LogText("PLC 종료 오류: " + ex.Message); }
                    finally
                    {
                        try
                        {
                            if (Marshal.IsComObject(PLC)) Marshal.FinalReleaseComObject(PLC);
                        }
                        catch (Exception ex) { LogText("PLC COM 해제 오류: " + ex.Message); }
                        finally { PLC = null; }
                    }
                }
            }
        }

        private void CheckPlcStop()
        {
            if (plcStop.IsSet) throw new OperationCanceledException();
        }

        private void WaitForCapture(int milliseconds)
        {
            if (plcStop.Wait(milliseconds)) throw new OperationCanceledException();
        }

        private void CheckPlcResult(int result, string operation)
        {
            if (result != 0)
                throw new InvalidOperationException(operation + " 실패: 0x" + result.ToString("X8"));
        }

        private void SetPlcDevice(string device, int value)
        {
            CheckPlcStop();
            CheckPlcResult(PLC.SetDevice(device, value), device + " 쓰기");
        }

        private bool ConnectPLC()
        {
            try
            {
                PLC = new ActProgType64();
                PLC.ActUnitType = 0x1A;
                PLC.ActProtocolType = 0x05;
                PLC.ActCpuType = 0xD5;
                PLC.ActPortNumber = 0x00;
                PLC.ActDestinationPortNumber = 5002;
                PLC.ActHostAddress = "192.168.3.1";
                PLC.ActNetworkNumber = 6;
                PLC.ActStationNumber = 1;
                PLC.ActSourceNetworkNumber = 6;
                PLC.ActSourceStationNumber = 15;
                PLC.ActTimeOut = 1000;

                int result = PLC.Open();

                if (result == 0)
                {
                    SetPlcStatus("PLC 연결 성공!", Color.Green);
                    return true;
                }
                else
                {
                    SetPlcStatus($"PLC 연결 실패! 오류 코드: {result}", Color.Red);

                    string alcode = "0x" + result.ToString("X").PadLeft(8, '0');
                    string alcoment4 = " ";
                    string alcoment5 = " ";
                    PLC_Mxcomponent_AlarmComment.AlarmComments_MX5.TryGetValue(alcode, out alcoment5);
                    PLC_Mxcomponent_AlarmComment.AlarmComments_MX4.TryGetValue(alcode, out alcoment4);


                    string errorText = DateTime.Now.ToString("yyyyMMdd_HHmmss") +
                                      "\r\n" + alcode +
                                      " : \r\nMX5 : " + alcoment5 +
                                      "\r\nMX4 : " + alcoment4;
                    PostUI(() => textBox_ex.Text = errorText);
                }
            }
            catch (Exception ex)
            {
                SetPlcStatus($"예외 발생 : {ex.Message}", Color.Red);
            }
            return false;
        }

        private void PollPLC()
        {
            CheckPlcStop();
            short insp1, insp2;
            CheckPlcResult(PLC.GetDevice2("R25010.0", out insp1), "1열 시작 비트 읽기");
            CheckPlcResult(PLC.GetDevice2("R25010.5", out insp2), "2열 시작 비트 읽기");
            if (insp1 == 0) inspectionFailedAwaitingReset[1] = false;
            if (insp2 == 0) inspectionFailedAwaitingReset[2] = false;

            int number = insp1 == 1 && !inspectionFailedAwaitingReset[1] ? 1
                : insp2 == 1 && !inspectionFailedAwaitingReset[2] ? 2 : 0;
            if (number == 0 || cameraManager == null) return;

            var inspectionTimer = Stopwatch.StartNew();
            try
            {
                // DirectShow 그래프의 생명주기는 UI 스레드에서만 변경합니다.
                Invoke(new Action(() => StartCameraStream(number)));
                if (!WaitForFirstFrame(number))
                    throw new InvalidOperationException($"CAM{number} 재연결 후에도 첫 프레임을 받지 못했습니다.");

                LoadRoiFromConfig();
                string result = number == 1 ? RunInference1FromPLC() : RunInference2FromPLC();
                CheckPlcStop();
                if (result.StartsWith("❌"))
                    throw new InvalidOperationException(result);

                SetPlcDevice(number == 1 ? "R25010.0" : "R25010.5", 0);
                SetPlcDevice(number == 1 ? "R25010.3" : "R25010.8", 1);
                LogText($"CAM{number} PLC 검사 완료 응답 시간: {inspectionTimer.ElapsedMilliseconds}ms");
            }
            catch (OperationCanceledException) when (plcStop.IsSet) { throw; }
            catch (Exception ex)
            {
                inspectionFailedAwaitingReset[number] = true;
                LogText(number + "열 검사 실패 (PLC 감시 계속): " + ex.Message +
                    " 시작 비트 OFF 후 다음 요청 대기.");
                // 실패 시 PLC 결과/완료 비트는 변경하지 않습니다.
            }
            finally
            {
                if (!closing && IsHandleCreated)
                {
                    try { Invoke(new Action(() => StopCameraStream(number))); }
                    catch (Exception ex) { LogText($"CAM{number} 스트림 정지 오류: {ex.Message}"); }
                }
            }
        }

        private bool WaitForFirstFrame(int number)
        {
            // 원본 프레임이 2초간 없으면 UI 감시에서 재연결합니다.
            // 재연결 후의 2초 안정화까지 포함하여 최대 6초 대기합니다.
            var timeout = Stopwatch.StartNew();
            while (timeout.ElapsedMilliseconds < 6000)
            {
                CheckPlcStop();
                if (cameraManager.IsReady(number)) return true;
                WaitForCapture(50);
            }
            return false;
        }

        private void InitializeCameras()
        {
            cameraManager = new CameraManager(LogText);
            try
            {
                var devices = new CameraDeviceCatalog().GetDevices();
                var deviceList = string.Join(Environment.NewLine + Environment.NewLine,
                    devices.Select(d => d.Name + Environment.NewLine + d.DevicePath));
                File.WriteAllText(Path.Combine(Application.StartupPath, "camera-devices.txt"), deviceList);
                var store = new CameraConfigurationStore(Path.Combine(Application.StartupPath, "cam.ini"));
                var previous = store.Load();
                var configuration = store.Load(devices);
                if (string.IsNullOrWhiteSpace(previous.Camera1DevicePath))
                    LogText("CAM1 경로 자동 설정: " + configuration.Camera1DevicePath);
                if (string.IsNullOrWhiteSpace(previous.Camera2DevicePath))
                    LogText("CAM2 경로 자동 설정: " + configuration.Camera2DevicePath);
                cameraManager.Start(configuration);
            }
            catch (Exception ex)
            {
                LogText("카메라 초기화 실패: " + ex.Message);
            }
            cameraStatusTimer.Tick += CameraStatusTimer_Tick;
            cameraStatusTimer.Start();
            CameraStatusTimer_Tick(this, EventArgs.Empty);
        }

        // 카메라 그래프의 시작/정지는 UI 스레드에서만 호출합니다.
        private void StartCameraStream(int number)
        {
            if (closing) throw new OperationCanceledException();
            streamUsers[number]++;
            if (streamUsers[number] > 1) return;
            firstFrameLogged[number] = false;
            firstRawFrameLogged[number] = false;
            cameraMissingSince[number] = DateTime.UtcNow;
            try
            {
                cameraManager.StartStream(number);
                LogText($"CAM{number} 스트림 시작 / 첫 프레임 대기");
            }
            catch (Exception ex)
            {
                LogText($"CAM{number} 스트림 시작 실패: {ex.Message}; 재연결 시도");
                lastReconnectAttempt[number] = DateTime.UtcNow;
                awaitingRecovery[number] = true;
                cameraMissingSince[number] = DateTime.UtcNow;
                try { cameraManager.ReconnectAndStart(number); }
                catch (Exception retryEx)
                {
                    LogText($"CAM{number} 재연결 오류: {retryEx.Message}");
                }
            }
        }

        private void StopCameraStream(int number)
        {
            if (streamUsers[number] == 0) return;
            streamUsers[number]--;
            if (streamUsers[number] > 0) return;
            LogFirstFrame(number);
            try { cameraManager?.StopStream(number); }
            finally
            {
                cameraMissingSince[number] = null;
                awaitingRecovery[number] = false;
                LogText($"CAM{number} 스트림 정지");
            }
        }

        private void LogFirstFrame(int number)
        {
            if (cameraManager == null) return;
            if (!firstRawFrameLogged[number])
            {
                long rawElapsed = cameraManager.FirstRawFrameMilliseconds(number);
                if (rawElapsed >= 0)
                {
                    firstRawFrameLogged[number] = true;
                    LogText($"CAM{number} RUN 후 첫 원본 프레임 수신: {rawElapsed}ms");
                }
            }
            if (firstFrameLogged[number]) return;
            long elapsed = cameraManager.FirstFrameMilliseconds(number);
            if (elapsed < 0) return;
            firstFrameLogged[number] = true;
            LogText($"CAM{number} RUN 후 안정화된 첫 유효 프레임 수신: {elapsed}ms");
        }

        private void CameraStatusTimer_Tick(object sender, EventArgs e)
        {
            if (closing || cameraManager == null) return;
            for (int number = 1; number <= 2; number++)
            {
                bool active = streamUsers[number] > 0;
                bool ready = active && CheckAndRecoverCamera(number);
                bool connected = cameraManager.IsConnected(number);
                Label label = number == 1 ? Label_CAM1_Status : Label_CAM2_Status;
                label.Text = ready ? $"CAM{number} 프레임 정상" :
                    !active ? (connected ? $"CAM{number} 연결 / 스트림 정지" : $"CAM{number} 연결 없음") :
                    $"CAM{number} 프레임 대기 / 복구 시도 중";
                label.ForeColor = ready || (!active && connected) ? Color.Green : Color.Red;
            }
        }

        private bool CheckAndRecoverCamera(int number)
        {
            LogFirstFrame(number);
            if (cameraManager.IsReady(number))
            {
                if (awaitingRecovery[number])
                    LogText($"CAM{number} 프레임 수신 복구 완료");
                awaitingRecovery[number] = false;
                cameraMissingSince[number] = null;
                return true;
            }

            // 안정화 중에도 원본 프레임이 계속 오면 카메라는 연결된 상태입니다.
            if (cameraManager.HasRecentRawFrame(number))
            {
                cameraMissingSince[number] = null;
                return false;
            }

            DateTime now = DateTime.UtcNow;
            if (!cameraMissingSince[number].HasValue)
            {
                cameraMissingSince[number] = now;
                LogText($"CAM{number} 프레임 수신 중단 감지");
            }

            if (now - cameraMissingSince[number].Value < CameraLostDelay ||
                now - lastReconnectAttempt[number] < CameraRetryInterval)
                return false;

            lastReconnectAttempt[number] = now;
            awaitingRecovery[number] = true;
            firstFrameLogged[number] = false;
            firstRawFrameLogged[number] = false;
            cameraMissingSince[number] = now;
            LogText($"CAM{number} 2초간 원본 프레임 없음 / 재연결 시도");
            try { cameraManager.ReconnectAndStart(number); }
            catch (Exception ex) { LogText($"CAM{number} 카메라 재연결 오류: {ex.Message}"); }

            // 그래프 연결만으로 복구를 판정하지 않고 새 프레임을 확인합니다.
            return false;
        }

        private Mat GetLatestFrameClone(int cameraNumber)
        {
            return cameraManager?.GetLatestFrameClone(cameraNumber);
        }
        private Bitmap CropRoiToBitmap(Mat frame, Rectangle roi, string tagForLog)
        {
            using (var cropMat = Cropper.CropRoi(frame, roi))
            {
                if (cropMat == null)
                {
                    LogText("❌ [" + tagForLog + "] ROI가 비어 있거나 프레임 범위를 벗어났습니다: " + roi);
                    return null;
                }
                return BitmapConverter.ToBitmap(cropMat);
            }
        }

        private void LoadRoiFromConfig()
        {
            lock (RoiConfig.FileSync)
            {
                string roiConfigPath = "config.json";
                if (File.Exists(roiConfigPath))
                {
                    var json = File.ReadAllText(roiConfigPath);
                    var config = JsonConvert.DeserializeObject<RoiConfig>(json);

                    roi1_A = config.Roi1_A;
                    roi1_B = config.Roi1_B;
                    roi2_A = config.Roi2_A;
                    roi2_B = config.Roi2_B;
                }
                else
                {
                    roi1_A = new Rectangle(453, 238, 300, 500);
                    roi1_B = new Rectangle(1003, 237, 300, 500);
                    roi2_A = new Rectangle(453, 400, 300, 500);
                    roi2_B = new Rectangle(1003, 400, 300, 500);
                }
            }
        }

        // 기존 RunInference1FromPLC 수정: camera1 사용
        private string RunInference1FromPLC()
        {
            return CaptureAndRunInference(1, roi1_A, roi1_B);
        }

        // RunInference2FromPLC도 camera2를 사용
        private string RunInference2FromPLC()
        {
            return CaptureAndRunInference(2, roi2_A, roi2_B);
        }

        private string CaptureAndRunInference(int number, Rectangle roiA, Rectangle roiB)
        {
            if (cameraManager == null || !cameraManager.IsReady(number))
                return "❌ camera" + number + "이 열려있지 않습니다.";

            var cropped1List = new List<Bitmap>();
            var cropped2List = new List<Bitmap>();
            try
            {
                WaitForCapture(200);
                for (int i = 0; i < 11; i++)
                {
                    CheckPlcStop();
                    using (var frameMat = GetLatestFrameClone(number))
                    {
                        if (frameMat == null || frameMat.Empty())
                        {
                            WaitForCapture(100);
                            continue;
                        }
                        if (i == 1)
                        {
                            using (var original = BitmapConverter.ToBitmap(frameMat))
                                SaveOriginalFrame(original, "camera" + number);
                        }

                        using (var bmpA = CropRoiToBitmap(frameMat, roiA, "ROI" + number + "_A"))
                        using (var bmpB = CropRoiToBitmap(frameMat, roiB, "ROI" + number + "_B"))
                        {
                            if (bmpA == null || bmpB == null || i == 0)
                            {
                                WaitForCapture(100);
                                continue;
                            }
                            cropped1List.Add(new Bitmap(bmpA));
                            cropped2List.Add(new Bitmap(bmpB));
                            ShowCropPreview(number, bmpA, bmpB);
                        }
                    }
                    WaitForCapture(200);
                }
                if (cropped1List.Count == 0 || cropped2List.Count == 0)
                    return "❌ ROI crop 결과가 없습니다. ROI 위치/크기와 카메라 프레임을 확인하세요.";
                CheckPlcStop();
                return RunModelWithPlcControl(cropped1List, cropped2List, number);
            }
            finally
            {
                foreach (var bitmap in cropped1List) bitmap.Dispose();
                foreach (var bitmap in cropped2List) bitmap.Dispose();
            }
        }

        private void ShowCropPreview(int number, Bitmap imageA, Bitmap imageB)
        {
            if (closing || IsDisposed || !IsHandleCreated) return;
            // Invoke가 끝날 때까지 입력 Bitmap을 유지합니다. 복사와 교체는 UI에서 수행합니다.
            Action update = () =>
            {
                if (closing || IsDisposed) return;
                PictureBox boxA = number == 1 ? pb_1_A : pb_2_A;
                PictureBox boxB = number == 1 ? pb_1_B : pb_2_B;
                Image oldA = boxA.Image;
                Image oldB = boxB.Image;
                boxA.Image = new Bitmap(imageA);
                boxB.Image = new Bitmap(imageB);
                oldA?.Dispose();
                oldB?.Dispose();
            };
            try
            {
                if (InvokeRequired) Invoke(update);
                else update();
            }
            catch (InvalidOperationException) when (closing || IsDisposed || !IsHandleCreated) { }
        }

        private string RunModelWithPlcControl(List<Bitmap> cropped1List, List<Bitmap> cropped2List, int roiIndex)
        {
            var labels1 = new List<string>();
            var labels2 = new List<string>();

            foreach (var cropped1 in cropped1List)
            {
                CheckPlcStop();
                labels1.Add(classifier.Classify(cropped1).Label);
            }
            foreach (var cropped2 in cropped2List)
            {
                CheckPlcStop();
                labels2.Add(classifier.Classify(cropped2).Label);
            }
            CheckPlcStop();
            // 최빈값 계산
            string mode1 = labels1.GroupBy(x => x).OrderByDescending(g => g.Count()).First().Key;
            string mode2 = labels2.GroupBy(x => x).OrderByDescending(g => g.Count()).First().Key;

            // PLC에 ZR 쓰기: detect=1, none=0
            WriteZR(54074, ModeToInt(mode1)); // mode1 → ZR54074
            WriteZR(54075, ModeToInt(mode2)); // mode2 → ZR54075


            // PLC 제어
            if (roiIndex == 1)
            {
                if (mode1 == "none")
                {
                    SetPlcDevice("R25010.A", 1);
                    LogCellid("ROI1_A", 84000);
                    LogRollerCount("롤러 사용횟수", 43163);  // ✅ 추가
                }
                if (mode2 == "none")
                {
                    SetPlcDevice("R25010.B", 1);
                    LogCellid("ROI1_B", 84400);
                    LogRollerCount("롤러 사용횟수", 43163);  // ✅ 추가
                }
            }
            else if (roiIndex == 2)
            {
                if (mode1 == "none")
                {
                    SetPlcDevice("R25010.A", 1);
                    LogCellid("ROI2_A", 84800);
                    LogRollerCount("롤러 사용횟수", 43163);  // ✅ 추가
                }
                if (mode2 == "none")
                {
                    SetPlcDevice("R25010.B", 1);
                    LogCellid("ROI2_B", 85200);
                    LogRollerCount("롤러 사용횟수", 43163);  // ✅ 추가
                }
            }

            if (mode1 == "none" && mode2 == "none")
            {
                SetPlcDevice("R25010.1", 1);
                LogText(" 롤러 교체 완료");
            }
            else if (mode1 == "detect" || mode2 == "detect")
            {
                SetPlcDevice("R25010.2", 1);
                LogText("이형지 폐기 시작 (하나라도 detect)");
            }

            // ✅ 최종 예측 결과는 로그 & 이미지 저장 분리
            LogText($"[ROI_{roiIndex}_A] 예측: {mode1}");
            LogText($"[ROI_{roiIndex}_B] 예측: {mode2}");

            // ✅ 최종 이미지 저장 (cap_image)
            var (pathA, pathB) = SaveImagesAndGetPaths(
                cropped1List.Last(),
                cropped2List.Last(),
                roiIndex,
                mode1,
                mode2
            );

            // ✅ cap_image에 저장된 파일만 TCP 전송
            try
            {
                System.Threading.Tasks.Task.Run(() =>
                {
                    if (!string.IsNullOrEmpty(pathA))
                        TcpImgSender.SendFile(pathA);

                    if (!string.IsNullOrEmpty(pathB))
                        TcpImgSender.SendFile(pathB);
                });
            }
            catch (Exception ex)
            {
                LogText("❌ TCP 전송 예외: " + ex.Message);
            }

            // ✅ 결과 문자열 반환
            string resultString = $"[ROI_{roiIndex}_A] 예측: {mode1}\r\n[ROI_{roiIndex}_B] 예측: {mode2}";

            return resultString;

        }


        private void btn_ROI1_Click(object sender, EventArgs e)
        {
            OpenRoiSettings(1);
        }

        private void btn_ROI2_Click(object sender, EventArgs e)
        {
            OpenRoiSettings(2);
        }

        private void OpenRoiSettings(int number)
        {
            if (closing || cameraManager == null) return;
            StartCameraStream(number);
            try
            {
                using (var roiForm = new RoiForm(number, () => GetLatestFrameClone(number)))
                    roiForm.ShowDialog(this);
            }
            finally { StopCameraStream(number); }
        }

        private void LogText(string message)
        {
            if (closing || IsDisposed || !IsHandleCreated) return;
            if (InvokeRequired)
            {
                PostUI(() => LogText(message));
                return;
            }

            // ---- 여기부터는 UI 스레드 ----
            string timeStamp = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss");

            string baseDirectory = @"D:\LinerScan_Logs\logs";
            string year = DateTime.Now.ToString("yyyy");
            string month = DateTime.Now.ToString("MM");
            string logDirectory = Path.Combine(baseDirectory, year, month);

            string logFileName = DateTime.Now.ToString("yyyyMMdd") + "_log.txt";
            string logFilePath = Path.Combine(logDirectory, logFileName);

            if (!Directory.Exists(logDirectory))
                Directory.CreateDirectory(logDirectory);

            string logLine = $"[{timeStamp}] {message}";

            var lines = tb_logbox.Lines.ToList();
            lines.Add(logLine);

            int maxLines = 100;
            if (lines.Count > maxLines)
                lines.RemoveRange(0, lines.Count - maxLines);

            tb_logbox.Lines = lines.ToArray();
            File.AppendAllText(logFilePath, logLine + Environment.NewLine);

            // ✅ 라벨 갱신도 이제 안전
            if (message.StartsWith("[ROI_1_A] 예측: "))
                Label_1A_Juge.Text = message.Split(new[] { ": " }, StringSplitOptions.None).Last();
            else if (message.StartsWith("[ROI_1_B] 예측: "))
                Label_1B_Juge.Text = message.Split(new[] { ": " }, StringSplitOptions.None).Last();
            else if (message.StartsWith("[ROI_2_A] 예측: "))
                Label_2A_Juge.Text = message.Split(new[] { ": " }, StringSplitOptions.None).Last();
            else if (message.StartsWith("[ROI_2_B] 예측: "))
                Label_2B_Juge.Text = message.Split(new[] { ": " }, StringSplitOptions.None).Last();
        }


        private void SaveOriginalFrame(Bitmap originalFrame, string cameraName)
        {
            try
            {
                string baseDir = @"D:\LinerScan_Logs\original_frame";
                string year = DateTime.Now.ToString("yyyy");
                string month = DateTime.Now.ToString("MM");
                string day = DateTime.Now.ToString("dd");

                string imageDir = Path.Combine(baseDir, year, month, day);

                if (!Directory.Exists(imageDir))
                    Directory.CreateDirectory(imageDir);

                string timeFilePart = DateTime.Now.ToString("yyMMdd_HHmmss");
                string fileName = $"{timeFilePart}_{cameraName}_원본.jpg";
                string savePath = Path.Combine(imageDir, fileName);

                originalFrame.Save(savePath, System.Drawing.Imaging.ImageFormat.Jpeg);
            }
            catch (Exception ex)
            {
                LogText($"❌ 원본 이미지 저장 실패: {ex.Message}");
            }
        }

        private (string pathA, string pathB) SaveImagesAndGetPaths(Bitmap imageA, Bitmap imageB, int roiIndex, string modeA, string modeB)
        {
            if (roiIndex <= 0) return (null, null);

            string baseDir = @"D:\LinerScan_Logs\cap_image";
            string year = DateTime.Now.ToString("yyyy");
            string month = DateTime.Now.ToString("MM");
            string day = DateTime.Now.ToString("dd");
            string imageDir = Path.Combine(baseDir, year, month, day);
            Directory.CreateDirectory(imageDir);

            string timeFilePart = DateTime.Now.ToString("yyMMdd_HHmmss");

            string pathA = null, pathB = null;

            if (imageA != null)
            {
                string fileA = $"{timeFilePart}_{roiIndex}열_A_{modeA}.jpg";
                pathA = Path.Combine(imageDir, fileA);
                imageA.Save(pathA, System.Drawing.Imaging.ImageFormat.Jpeg);
            }

            if (imageB != null)
            {
                string fileB = $"{timeFilePart}_{roiIndex}열_B_{modeB}.jpg";
                pathB = Path.Combine(imageDir, fileB);
                imageB.Save(pathB, System.Drawing.Imaging.ImageFormat.Jpeg);
            }

            return (pathA, pathB);
        }

        private void LogCellid(string label, int startAddress)
        {
            const int wordLength = 8; // 8워드 = 16바이트
            int[] buffer = new int[wordLength];

            int result = PLC.ReadDeviceBlock($"ZR{startAddress}", wordLength, out buffer[0]);

            if (result == 0)
            {
                byte[] bytes = new byte[wordLength * 2];

                for (int i = 0; i < wordLength; i++)
                {
                    bytes[i * 2] = (byte)(buffer[i] & 0xFF);             // 하위 바이트
                    bytes[i * 2 + 1] = (byte)((buffer[i] >> 8) & 0xFF);   // 상위 바이트
                }

                string asciiStr = System.Text.Encoding.ASCII.GetString(bytes).TrimEnd('\0');
                LogText($"{label} - Cell ID: {asciiStr}");

                // ✅ 해당 라벨에 출력
                PostUI(() =>
                {
                    switch (label)
                    {
                        case "ROI1_A":
                            Label_1A_Cell_id.Text = asciiStr;
                            break;
                        case "ROI1_B":
                            Label_1B_Cell_id.Text = asciiStr;
                            break;
                        case "ROI2_A":
                            Label_2A_Cell_id.Text = asciiStr;
                            break;
                        case "ROI2_B":
                            Label_2B_Cell_id.Text = asciiStr;
                            break;
                    }
                });
            }
            else
            {
                LogText($"{label} - ZR{startAddress} ASCII 읽기 실패! (오류 코드: {result})");
            }
        }

        private void LogRollerCount(string label, int address)
        {
            int[] buffer = new int[1];
            int result = PLC.ReadDeviceBlock($"ZR{address}", 1, out buffer[0]);

            if (result == 0)
            {
                LogText($"{label} : {buffer[0]}");  // 롤러 사용횟수 : 297
            }
            else
            {
                LogText($"{label} 읽기 실패! (오류 코드: {result})");
            }
        }

        // ZR 레지스터에 쓰기
        private void WriteZR(int address, int value)
        {
            CheckPlcStop();
            int[] data = { value };
            CheckPlcResult(PLC.WriteDeviceBlock($"ZR{address}", 1, ref data[0]), $"ZR{address} 쓰기");
            LogText($"ZR{address} <= {value} (쓰기 성공)");
        }

        private int ModeToInt(string mode)
        {
            // detect -> 1, none -> 0 (그 외 입력도 안전하게 0)
            return string.Equals(mode, "detect", StringComparison.OrdinalIgnoreCase) ? 1 : 0;
        }

        private void RestoreWindow()
        {
            if (closing) return;

            Show();

            if (WindowState == FormWindowState.Minimized)
                WindowState = FormWindowState.Normal;

            Activate();
            notifyIcon1.Visible = false;
        }

        // 종료 시 카메라 해제
        protected override async void OnFormClosing(FormClosingEventArgs e)
        {
            // 자원 정리가 끝난 뒤에는 실제 종료 허용
            if (shutdownComplete)
            {
                base.OnFormClosing(e);
                return;
            }

            // 종료 처리 중 중복 요청 방지
            if (closing)
            {
                e.Cancel = true;
                return;
            }

            // X 버튼 / Alt+F4: 종료하지 않고 트레이로 숨기기
            if (!exitRequested &&
                e.CloseReason == CloseReason.UserClosing)
            {
                e.Cancel = true;
                notifyIcon1.Visible = true;
                Hide();
                return;
            }

            // 트레이 메뉴의 '종료' 등 실제 종료 요청
            base.OnFormClosing(e);

            if (e.Cancel)
                return;

            e.Cancel = true;
            closing = true;

            // 카메라 상태 감시와 PLC 작업에 종료 요청
            cameraStatusTimer.Stop();
            plcStop.Set();

            // UI를 유지하면서 PLC 스레드 종료 대기
            await Task.Yield();

            if (plcThread != null)
                await Task.Run(() => plcThread.Join());

            // PLC 스레드 종료 후 자원 해제
            TcpImgSender.Stop();

            cameraStatusTimer.Dispose();

            cameraManager?.Dispose();
            cameraManager = null;

            classifier?.Dispose();
            classifier = null;

            foreach (var box in new[] { pb_1_A, pb_1_B, pb_2_A, pb_2_B })
            {
                box.Image?.Dispose();
                box.Image = null;
            }

            plcStop.Dispose();

            // 트레이 아이콘 제거
            notifyIcon1.Visible = false;
            notifyIcon1.Dispose();

            // 다시 Close를 호출하면 위의 shutdownComplete 분기로 실제 종료
            shutdownComplete = true;
            Close();
        }

        
    }
}

