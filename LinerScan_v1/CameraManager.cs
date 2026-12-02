using System;
using System.Collections.Generic;
using OpenCvSharp;

namespace LinerScan.Cameras
{
    // Lifecycle methods stay on the owning UI thread; queries from the PLC worker are synchronized.
    public sealed class CameraManager : IDisposable
    {
        private readonly Dictionary<int, DirectShowCamera> cameras = new Dictionary<int, DirectShowCamera>();
        private readonly object cameraSync = new object();
        private readonly Action<string> log;
        private CameraConfiguration configuration;
        /// <summary>
        /// 카메라 연결 결과를 전달할 로그 콜백을 보관합니다. null이면 로그를 전달하지 않습니다.
        /// </summary>
        public CameraManager(Action<string> log) { this.log = log; }

        /// <summary>
        /// 설정을 검증한 뒤 기존 연결을 종료하고 CAM1/CAM2를 지정 경로로 연결합니다.
        /// CAM 번호는 검사 위치를 나타내는 논리 번호이며 OpenCV 장치 Index가 아닙니다.
        /// 생명주기 관리를 위해 소유 UI 스레드에서 호출합니다.
        /// </summary>
        public void Start(CameraConfiguration configuration)
        {
            lock (cameraSync)
            {
                configuration.Validate();
                Stop();
                this.configuration = configuration;
                Open(1, configuration.Camera1DevicePath);
                Open(2, configuration.Camera2DevicePath);
            }
        }

        /// <summary>
        /// 지정한 논리 번호의 카메라를 열고 스트림 정지 상태로 관리 목록에 등록합니다.
        /// 연결 실패 시 해당 카메라를 해제하고 오류를 기록하여 다른 카메라의 연결을 계속할 수 있게 합니다.
        /// </summary>
        private void Open(int number, string path)
        {
            var camera = new DirectShowCamera(path);
            try
            {
                camera.Open();
                cameras.Add(number, camera);
                log?.Invoke($"CAM{number} DirectShow 연결 (스트림 정지): {path}");
            }
            catch (Exception ex)
            {
                camera.Dispose();
                log?.Invoke($"CAM{number} 연결 실패: {ex.Message}");
            }
        }

        /// <summary>
        /// 프레임이 끊긴 카메라 한 대만 닫고 같은 DevicePath로 다시 연결합니다.
        /// Start와 마찬가지로 소유 UI 스레드에서 호출합니다.
        /// </summary>
        public void Reconnect(int number)
        {
            lock (cameraSync)
            {
                if (configuration == null || (number != 1 && number != 2))
                    throw new InvalidOperationException($"CAM{number} 연결 설정이 없습니다.");

                string path = number == 1 ? configuration.Camera1DevicePath : configuration.Camera2DevicePath;
                DirectShowCamera oldCamera;
                if (cameras.TryGetValue(number, out oldCamera))
                {
                    cameras.Remove(number);
                    try { oldCamera.Dispose(); }
                    catch (Exception ex) { log?.Invoke($"CAM{number} 연결 해제 오류: {ex.Message}"); }
                }

                Open(number, path);
            }
        }

        /// <summary>카메라 연결은 유지한 채 선택한 스트림만 시작합니다.</summary>
        public void StartStream(int number)
        {
            lock (cameraSync)
            {
                DirectShowCamera camera;
                if (!cameras.TryGetValue(number, out camera))
                    throw new InvalidOperationException($"CAM{number} 카메라가 연결되지 않았습니다.");
                camera.StartStream();
            }
        }

        /// <summary>선택한 카메라의 스트림만 멈춥니다.</summary>
        public void StopStream(int number)
        {
            lock (cameraSync)
            {
                DirectShowCamera camera;
                if (cameras.TryGetValue(number, out camera)) camera.StopStream();
            }
        }

        public bool IsConnected(int number)
        {
            lock (cameraSync) return cameras.ContainsKey(number);
        }

        public bool HasRecentRawFrame(int number)
        {
            lock (cameraSync)
            {
                DirectShowCamera camera;
                return cameras.TryGetValue(number, out camera) && camera.HasRecentRawFrame;
            }
        }

        public long FirstRawFrameMilliseconds(int number)
        {
            lock (cameraSync)
            {
                DirectShowCamera camera;
                return cameras.TryGetValue(number, out camera) ? camera.FirstRawFrameMilliseconds : -1;
            }
        }

        public long FirstFrameMilliseconds(int number)
        {
            lock (cameraSync)
            {
                DirectShowCamera camera;
                return cameras.TryGetValue(number, out camera) ? camera.FirstFrameMilliseconds : -1;
            }
        }

        /// <summary>닫힌 그래프를 다시 열고 새 스트림을 시작합니다.</summary>
        public void ReconnectAndStart(int number)
        {
            lock (cameraSync)
            {
                Reconnect(number);
                StartStream(number);
            }
        }

        /// <summary>
        /// 해당 카메라가 등록되어 있고 최근의 유효한 프레임을 제공할 수 있는지 반환합니다.
        /// </summary>
        public bool IsReady(int number)
        {
            lock (cameraSync)
            {
                DirectShowCamera camera;
                return cameras.TryGetValue(number, out camera) && camera.IsReady;
            }
        }

        /// <summary>
        /// 해당 카메라의 최신 프레임 복사본을 반환합니다. 카메라나 유효한 프레임이 없으면 null입니다.
        /// 반환된 Mat은 호출자가 사용 후 Dispose해야 합니다.
        /// </summary>
        public Mat GetLatestFrameClone(int number)
        {
            lock (cameraSync)
            {
                DirectShowCamera camera;
                return cameras.TryGetValue(number, out camera) ? camera.GetLatestFrameClone() : null;
            }
        }

        /// <summary>
        /// 등록된 카메라를 순서대로 해제하고 관리 목록을 비웁니다.
        /// Start 및 프레임 조회와 생명주기 변경이 겹치지 않도록 소유 UI 스레드에서 호출합니다.
        /// </summary>
        public void Stop()
        {
            lock (cameraSync)
            {
                try { foreach (var camera in cameras.Values) camera.Dispose(); }
                finally { cameras.Clear(); }
            }
        }
        /// <summary>
        /// Stop을 호출하여 관리 중인 카메라 연결과 프레임 자원을 정리합니다.
        /// </summary>
        public void Dispose() => Stop();
    }
}
